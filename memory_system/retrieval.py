"""L2/L3 retrieval: query routing, the L3 fact fast path, and RRF fusion.

Shape of one ``search`` call:

1. **Route** the query with a ~0 ms heuristic classifier
   (``point`` / ``relational`` / ``global`` / ``temporal``). The route is
   recorded for observability; it does not change which path runs.
2. **L2 recall** always runs: vector kNN + FTS5 lexical hits, re-ranked by
   ``similarity × (0.2 + 0.8 × retention)``.
3. **L3 fast path** always runs: vector seeds -> bounded graph expansion ->
   path scoring. Target < 200 ms with a small graph.
4. **Fuse** the ranked lists with Reciprocal Rank Fusion. RRF is rank-based, so
   lists whose scores live on different scales (cosine, bm25) combine without
   calibration.

**The deep path is gone.** Personalized PageRank, community summaries and
iterative rewrites were routed to but never reachable from a real call: the
only tool entry point passed ``mode="auto"``, so ``plan.explicit`` was never
true and every fact PPR produced was discarded (``retrieval.py``'s own guard).
Measured on the live store, that left a 331-edge graph with
``avg_degree = 1.03`` — almost disconnected, so multi-hop expansion had nowhere
to go anyway. L3's real job here turned out to be *fact lookup*: a query
matching no episode still gets its entities' edges. That is what the fast path
does, so it is what remains.

**Expansion is type-constrained** by an edge whitelist and a hard hop cap, and
every expanded node carries the path that reached it so the answer can explain
itself.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Sequence

from .candidate_graph import CandidateGraph, build_candidate_graph, seed_pool
from .config import MemoryConfig
from .embedding import EmbeddingProvider
from .evidence import (
    candidates_from_graph,
    relations_from_verified,
    suppress_redundant,
    verify_edges,
)
from .forest import select
from .l2 import EpisodeHit, EpisodicMemory
from .l3 import Edge, Entity, SemanticMemory
from .links import EpisodeLinker
from .serialize import serialize
from .storage import Store, json_loads
from .text import estimate_tokens, fts_match_expression, keywords

Mode = Literal["auto", "fast"]
QueryKind = Literal["point", "relational", "global", "temporal"]

# The forest's constants (κ, λ, pool sizes) live in ``config.ForestConfig``, not
# here: two copies of a tuned number drift apart, and the config is what a reader
# can actually change. ``FOREST_POOL``/``FOREST_KAPPA``/``FOREST_LAMBDA`` were
# removed when the selector was wired in for that reason.

CJK_RELATIONAL = ("的关系", "什么关系", "之间", "影响", "导致", "依赖", "关联", "为什么", "如何影响")
EN_RELATIONAL = ("relationship", "related", "connect", "why does", "leads to", "causes", "depends on", "between")
GLOBAL_MARKERS = ("总结", "概述", "整体", "汇总", "都有哪些", "全部", "概况", "summary", "overview", "overall", "all of", "in general")
TEMPORAL_MARKERS = ("以前", "之前", "当时", "历史", "曾经", "以前是", "后来", "之前是", "previously", "used to", "before", "earlier", "last year", "on ")


@dataclass(slots=True)
class RoutePlan:
    kind: QueryKind
    reasons: list[str] = field(default_factory=list)
    latency_us: int = 0


def edge_lost_its_sources(edge: Edge, forgotten: set[str]) -> bool:
    """True when every episode citing ``edge`` was user-forgotten.

    An edge with no recorded provenance stays: nothing says a user asked for it
    to go (hand-written or imported edges carry no episodes), and hiding it
    would need a marker that does not exist.
    """
    sources = edge.meta.get("episode_ids") or ()
    return bool(forgotten) and bool(sources) and all(source in forgotten for source in sources)


@dataclass(slots=True)
class SearchOptions:
    project_ids: Sequence[str] = ()
    mode: Mode = "auto"
    k_l2: int = 6
    k_l3: int = 8
    include_dormant: bool = False
    max_hops: int | None = None
    as_of: str | None = None
    token_budget: int = 2000
    explain: bool = False
    # Query-aware evidence forest (GraphMemix §3.5). **On by default**: the
    # forest is the recall *mechanism*, not an optional extra -- top-K reranking
    # is exactly the baseline the paper replaces, and leaving it as the default
    # meant the selector never ran. ``legacy_topk=True`` restores the old
    # re-rank-and-cut behaviour so the two can be compared on the same store.
    forest: bool = True
    legacy_topk: bool = False
    # Selection ceiling. This bounds the *proposal* stage of the solver (paper
    # K), not what a reader may receive: ``reader_budget_tokens`` /
    # ``reader_max_items`` limit serialization separately.
    forest_k: int = 10


@dataclass(slots=True)
class FactHit:
    edge: Edge
    head: Entity
    tail: Entity
    score: float
    similarity: float
    path: list[str] = field(default_factory=list)
    source: str = "vector"
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge.edge_id,
            "fact": f"{self.head.name} --{self.edge.relation}--> {self.tail.name}",
            "head": self.head.name,
            "relation": self.edge.relation,
            "tail": self.tail.name,
            "confidence": round(self.edge.confidence, 3),
            "valid_from": self.edge.valid_from,
            "valid_to": self.edge.valid_to,
            "disputed": self.edge.disputed,
            "score": round(self.score, 4),
            "similarity": round(self.similarity, 4),
            "source": self.source,
            "path": self.path,
            "episode_ids": list(self.edge.meta.get("episode_ids", [])),
            "anchor_id": self.edge.anchor_id,
        }


@dataclass(slots=True)
class SearchResult:
    query: str
    route: RoutePlan
    facts: list[FactHit]
    episodes: list[EpisodeHit]
    paths: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    degraded: str | None = None
    # Budget trimming is normal operation, not a fault: keep it out of
    # ``degraded`` so a caller watching that field still sees real failures.
    trimmed: bool = False
    tokens_estimated: int = 0
    # Present only when the forest selected the L2 half; reports what the
    # selector chose (nodes, trusted edges, component count, per-item utility and
    # serialization depth) so a caller can tell "found more" from "reordered the
    # same", and so an answer can explain why a low-similarity memory is present.
    forest: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "route": {
                "kind": self.route.kind,
                "reasons": self.route.reasons,
            },
            "facts": [f.to_dict() for f in self.facts],
            "episodes": [e.to_dict() for e in self.episodes],
            "paths": self.paths,
            "timings_ms": self.timings_ms,
            "degraded": self.degraded,
            "trimmed": self.trimmed,
            "forest": self.forest,
        }

    @property
    def empty(self) -> bool:
        return not self.facts and not self.episodes


# ── routing ─────────────────────────────────────────────────────────────


def route_query(query: str) -> RoutePlan:
    """~10 µs heuristic router; returns a plan, never raises."""
    started = time.perf_counter()
    text = (query or "").strip().lower()
    reasons: list[str] = []
    kind: QueryKind = "point"
    if any(marker in text for marker in GLOBAL_MARKERS) or text.endswith("有哪些"):
        kind = "global"
        reasons.append("global_marker")
    elif any(marker in text for marker in CJK_RELATIONAL) or any(
        marker in text for marker in EN_RELATIONAL
    ):
        kind = "relational"
        reasons.append("relational_marker")
    if any(marker in text for marker in TEMPORAL_MARKERS):
        reasons.append("temporal_hint")
        if kind == "point":
            kind = "temporal"
    # Long multi-entity questions need more than a point lookup.
    term_count = len(keywords(text, limit=12))
    if kind == "point" and term_count >= 6:
        kind = "relational"
        reasons.append("dense_query")
    plan = RoutePlan(kind=kind, reasons=reasons)
    plan.latency_us = int((time.perf_counter() - started) * 1_000_000)
    return plan


# ── engine ──────────────────────────────────────────────────────────────


class Retriever:
    """Runs L2 + L3 recall and fuses the answers."""

    def __init__(
        self,
        store: Store,
        config: MemoryConfig,
        embeddings: EmbeddingProvider,
        *,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
        embedding_cache: Any | None = None,
        links: EpisodeLinker | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.cfg = config.l3
        self.embeddings = embeddings
        self.episodic = episodic
        self.semantic = semantic
        self.links = links
        self._cache = embedding_cache
        self._tokenizer = config.lexical.tokenizer
        self._adjacency_cache: tuple[tuple, str, dict[str, list[Edge]]] | None = None

    # ══ public ═════════════════════════════════════════════════════════
    def search(self, query: str, options: SearchOptions | None = None) -> SearchResult:
        options = options or SearchOptions()
        query = (query or "").strip()
        project_ids = list(options.project_ids)
        started = time.perf_counter()
        plan = route_query(query)
        if options.mode == "fast":
            plan.reasons.append("explicit_fast")
        result = SearchResult(query=query, route=plan, facts=[], episodes=[])
        if not query or not project_ids:
            return result

        # 1. L2 recall. Two mutually exclusive paths:
        #
        #    * forest (default) -- build a bounded candidate graph from the
        #      query, verify which relations carry evidence, and let the forest
        #      objective decide *which memories are in the answer*;
        #    * legacy_topk -- rerank and cut at k_l2 (the baseline the paper
        #      replaces, kept for A/B measurement on the same store).
        #
        # ``include_archived`` stays False either way: a user-archived row must
        # not come back just because the caller widened the decay window.
        t0 = time.perf_counter()
        use_forest = options.forest and not options.legacy_topk
        if use_forest:
            try:
                result.episodes, result.forest = self._select_forest(
                    query, project_ids, options, result
                )
            except Exception as exc:  # noqa: BLE001 - selection is an enhancement
                # A forest that fails must not cost the caller its recall. Fall
                # back to the point-wise list, which is the pre-forest behaviour:
                # returning nothing because the selector raised would be strictly
                # worse than the baseline it replaced.
                result.forest = None
                result.degraded = f"forest_failed: {type(exc).__name__}: {exc}"
                try:
                    result.episodes = self.episodic.search(
                        query,
                        project_ids=project_ids,
                        k=options.k_l2,
                        include_dormant=options.include_dormant,
                        until=options.as_of,
                    )
                except Exception as fallback_exc:  # noqa: BLE001
                    result.degraded = (
                        f"l2_search_failed: {type(fallback_exc).__name__}: {fallback_exc}"
                    )
                    result.episodes = []
        else:
            try:
                result.episodes = self.episodic.search(
                    query,
                    project_ids=project_ids,
                    k=options.k_l2,
                    include_dormant=options.include_dormant,
                    until=options.as_of,
                )
            except Exception as exc:  # noqa: BLE001 - recall must never break the turn
                result.degraded = f"l2_search_failed: {type(exc).__name__}: {exc}"
                result.episodes = []
        result.timings_ms["l2"] = round((time.perf_counter() - t0) * 1000, 2)

        # Reinforcement happens once, on the final selection. On the forest path
        # the pool is a scratch surface: reinforcing it would count memories the
        # objective then dropped as if they had been recalled.
        if use_forest and result.episodes:
            try:
                ids = [hit.episode.memory_id for hit in result.episodes]
                if self.episodic.cfg.reinforce_on_retrieve:
                    self.episodic.reinforce(ids)
            except Exception:  # noqa: BLE001 - reinforcement is not recall
                pass

        # 2. L3 fast path
        t0 = time.perf_counter()
        fast_lists: list[list[FactHit]] = []
        try:
            fast_lists.append(self._fast_path(query, project_ids, plan, options))
        except Exception as exc:  # noqa: BLE001
            result.degraded = f"l3_fast_failed: {type(exc).__name__}: {exc}"
        result.timings_ms["l3_fast"] = round((time.perf_counter() - t0) * 1000, 2)

        # 3. Fuse everything, then cut to budget.
        fused = rrf_fuse(
            fast_lists,
            key=lambda hit: hit.edge.edge_id,
            k=self.cfg.rrf_k,
            weights=[1.0] * len(fast_lists),
        )
        result.facts = fused[: max(options.k_l3, 1)]
        for i, hit in enumerate(result.facts):
            hit.rank = i + 1
        if options.explain:
            result.paths = [
                {"edge_id": h.edge.edge_id, "source": h.source, "path": h.path} for h in result.facts
            ]
        result.tokens_estimated = self._estimate_tokens(result)
        self._apply_budget(result, options.token_budget)
        result.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    # ══ forest selection ════════════════════════════════════════════════
    def _select_forest(
        self,
        query: str,
        project_ids: Sequence[str],
        options: SearchOptions,
        result: SearchResult,
    ) -> tuple[list[EpisodeHit], dict[str, Any]]:
        """L2 half as an evidence forest (GraphMemix §3.3-§3.5, §A.5).

        The four stages map one-to-one onto the paper:

        1. *seed* -- multi-view retrieval, max-pooled (`candidate_graph.seed_pool`);
        2. *expand* -- bounded H-hop discovery graph, capped at M candidates;
        3. *verify* -- node utility ``p_i`` and role-gated relation reliability
           (``evidence``), with the LLM verifiers replaceable by structure;
        4. *solve* -- the two-stage forest solver, then §A.5 serialization.

        Every stage is bounded by config, so the cost is a function of the pool
        size rather than of the archive. If any stage raises, ``search`` falls
        back to the point-wise list and records ``forest_failed`` in ``degraded``
        -- the selector must be able to fail without costing the caller recall.
        """
        fcfg = self.config.forest
        timings = result.timings_ms

        seeds, seed_truncated = seed_pool(
            self.episodic,
            query,
            project_ids,
            cfg=fcfg,
            include_dormant=options.include_dormant,
            until=options.as_of,
        )
        if not seeds:
            return [], {"nodes": 0, "seeds": 0, "edges": 0, "empty": True}

        graph = build_candidate_graph(
            seeds,
            episodic=self.episodic,
            linker=self.links,
            project_ids=project_ids,
            cfg=fcfg,
            seed_truncated=seed_truncated,
            query=query,
            include_dormant=options.include_dormant,
        )
        timings["forest_graph"] = graph.timings_ms.get("total", 0.0)

        # Edges are verified before utilities because an expanded node's support
        # is derived from the anchor that explains it (see ``anchor_support``).
        verified = verify_edges(graph, cfg=fcfg)
        candidates = candidates_from_graph(graph, cfg=fcfg, verified=verified)
        # Two near-identical memories would each clear kappa on their own, so
        # the solver would keep both as independent chains. Suppress restatements
        # before selection, not after: dropping one afterwards would leave the
        # objective describing a set that was never chosen.
        candidates, suppressed = suppress_redundant(candidates, graph, cfg=fcfg)
        if suppressed:
            dropped_ids = {dropped for dropped, _ in suppressed}
            graph = _without_nodes(graph, dropped_ids)
            verified = [v for v in verified if v.node_id not in dropped_ids]
        relations = relations_from_verified(verified)

        k = max(1, min(options.forest_k, len(candidates)))
        selection = select(
            candidates,
            relations,
            k=k,
            kappa=fcfg.kappa,
            lam=fcfg.lam,
        )

        utilities = {c.id: c.utility for c in candidates}
        roles = {}
        for edge in verified:
            lo, hi = (edge.anchor_id, edge.node_id)
            roles[(lo, hi) if lo <= hi else (hi, lo)] = edge.role
        retrieval_order = {
            node.memory_id: node.retrieval_rank for node in graph.ordered_nodes()
        }
        ordered = serialize(
            selection,
            utilities=utilities,
            roles=roles,
            retrieval_order=retrieval_order,
        )

        # Map back to the pool's ``EpisodeHit`` objects so retention, state and
        # the episode itself stay attached to the selection.
        pool: dict[str, EpisodeHit] = {
            hit.episode.memory_id: hit
            for hit in _pool_hits(graph, self.episodic)
        }
        # The objective decides *which* memories are evidence; the caller's limit
        # and the reader item cap decide how many a reader actually receives. Both
        # must be honoured here, or "limit" becomes advisory: with the forest on by
        # default, ``memory_search(limit=3)`` returned 4 because ``k_l2`` only ever
        # reached the legacy path.
        #
        # Trimming follows serialization order and cuts at a *chain boundary*
        # where it can: items arrive grouped by component with each anchor before
        # its children, so a cut between components drops whole chains rather
        # than orphaning a child from the anchor that justified it.
        #
        # The cap itself is hard. An earlier version kept admitting items past
        # ``limit`` when their component had already been opened, "so a chain
        # stays whole" -- which let a multi-member chain push the returned count
        # over the caller's limit (``limit=3`` yielded 4), exactly the contract
        # violation this cap exists to prevent. One entry of a chain is still
        # evidence; an over-long answer is a broken promise, so the boundary is
        # preferred and never bought with count.
        limit = max(1, min(options.k_l2, fcfg.reader_max_items))
        items = ordered.items
        if len(items) > limit:
            # Prefer to stop where the next item would open a new chain: the last
            # kept chain is then complete. Fall back to a plain prefix when the
            # chains are coarser than the limit (a single chain longer than
            # ``limit`` cannot be honoured boundary-first without returning
            # nothing).
            boundary = len(items)
            for index in range(1, min(limit, len(items) - 1) + 1):
                if items[index].component != items[index - 1].component:
                    boundary = index
                    break
            keep = min(limit, boundary) if boundary <= limit else limit
            report_note = len(items) - keep
            items = items[:keep]
        else:
            report_note = 0

        picked: list[EpisodeHit] = []
        for item in items:
            hit = pool.get(item.memory_id)
            if hit is None:
                continue
            hit.rank = item.rank
            hit.utility = item.utility
            hit.component = item.component
            hit.depth = item.depth
            hit.via_anchor = item.via[0] if item.via else None
            hit.via_role = item.via[1] if item.via else None
            picked.append(hit)

        report: dict[str, Any] = {
            "graph": graph.to_dict(),
            "candidates": len(candidates),
            "suppressed_redundant": [
                {"memory_id": dropped, "restates": kept_for}
                for dropped, kept_for in suppressed
            ],
            "k": k,
            "verified_edges": len(verified),
            "objective": round(selection.objective, 6),
            "components": selection.components,
            "roots": list(ordered.roots),
            "selected": len(picked),
            # How many selected memories the reader budget cut. Distinct from
            # ``suppressed_redundant``: those were never evidence, these were
            # evidence that did not fit the requested count.
            "trimmed_by_budget": report_note,
            "edges": [
                {"anchor_id": v.anchor_id, "node_id": v.node_id,
                 "role": v.role, "weight": round(v.weight, 4)}
                for v in verified
                if v.node_id in {p.episode.memory_id for p in picked}
            ],
            "serialization": [
                {"memory_id": i.memory_id, "rank": i.rank,
                 "component": i.component, "depth": i.depth}
                for i in ordered.items
            ],
            "timings_ms": dict(timings),
        }
        if len(selection.nodes) >= fcfg.max_exact_subsets:
            # The proposal hit the exact-refinement ceiling: the returned forest
            # is still valid, but it is the frozen proposal rather than the exact
            # optimum over all subsets. Say so instead of implying optimality.
            report["degraded"] = "proposal_at_exact_ceiling"
        return picked, report

    # ══ fast path ══════════════════════════════════════════════════════
    def _fast_path(
        self, query: str, project_ids: Sequence[str], plan: RoutePlan, options: SearchOptions
    ) -> list[FactHit]:
        """Vector seeds -> bounded multi-hop expansion -> path scoring."""
        seeds = self._vector_seeds(query, project_ids, k=self.cfg.fast_seed_k)
        lexical = self._lexical_facts(query, project_ids, limit=self.cfg.fast_seed_k)
        seed_ids = {e.entity_id: sim for e, sim in seeds}
        for entity, sim in lexical:
            seed_ids[entity.entity_id] = max(seed_ids.get(entity.entity_id, 0.0), sim)
        if not seed_ids:
            return []

        max_hops = min(options.max_hops or self.cfg.fast_max_hops, self.cfg.fast_max_hops)
        adjacency = self._adjacency(project_ids, as_of=options.as_of)
        entities = self.semantic.load_entities(project_ids)
        deadline = time.perf_counter() + self.cfg.fast_timeout_ms / 1000.0

        # Precision half: edges incident to the seeds themselves. An edge is
        # scored by how well its *matched endpoint* answers the query, damped
        # when the seed is the head (the relation's direction carries meaning:
        # "what does X depend on" is stronger than "what depends on X").
        hits: dict[str, FactHit] = {}
        for entity_id, sim in seed_ids.items():
            for edge in adjacency.get(entity_id, ()):
                if edge.disputed:
                    continue
                orientation = 1.0 if edge.tail_id == entity_id else 0.85
                seed_score = sim * edge.confidence * orientation
                self._record_fact(hits, edge, entities, seed_score, ["seed"], "vector")

        # Recall half: expand outward, decaying by hop count and edge weight.
        frontier: dict[str, tuple[float, list[str]]] = {
            eid: (sim, [eid]) for eid, sim in seed_ids.items()
        }
        visited = set(seed_ids)
        for hop in range(1, max_hops + 1):
            if time.perf_counter() > deadline:
                break
            if len(visited) > self.cfg.fast_max_nodes:
                break
            next_frontier: dict[str, tuple[float, list[str]]] = {}
            for entity_id, (sim, path) in frontier.items():
                for edge in adjacency.get(entity_id, ()):
                    spec = self.semantic.relation_spec(edge.relation)
                    if not self._edge_traversable(edge.relation, spec):
                        continue
                    weight = spec.weight if spec else 0.5
                    other = edge.tail_id if edge.head_id == entity_id else edge.head_id
                    attained = sim * (self.cfg.fast_hop_decay**hop) * weight
                    if attained < 0.05:
                        continue
                    new_path = [*path, edge.relation]
                    # Path score (design §5.3): confidence * 1/sqrt(depth) * similarity.
                    path_score = edge.confidence * attained / ((hop + 1) ** 0.5)
                    self._record_fact(hits, edge, entities, path_score, new_path, f"path:{hop}")
                    if other not in visited:
                        visited.add(other)
                        best = next_frontier.get(other)
                        if best is None or best[0] < attained:
                            next_frontier[other] = (attained, new_path)
            frontier = next_frontier
            if not frontier:
                break
        out = list(hits.values())
        out.sort(key=lambda h: -h.score)
        return out[: self.cfg.fast_seed_k * 4]

    def _record_fact(
        self,
        hits: dict[str, FactHit],
        edge: Edge,
        entities: dict[str, Entity],
        score: float,
        path: list[str],
        source: str,
    ) -> None:
        """Keep the best-scoring sighting of each edge.

        ``score`` is the caller-computed path/seed score; ``similarity`` stores
        the same number so callers can read one field regardless of source.
        """
        head = entities.get(edge.head_id)
        tail = entities.get(edge.tail_id)
        if head is None or tail is None:
            return
        prev = hits.get(edge.edge_id)
        if prev is not None and prev.score >= score:
            return
        hits[edge.edge_id] = FactHit(
            edge=edge, head=head, tail=tail, score=score, similarity=score,
            path=path, source=source,
        )

    def _adjacency(self, project_ids: Sequence[str], *, as_of: str | None = None) -> dict[str, list[Edge]]:
        """Current-edge adjacency for the given projects, or as-of adjacency.

        Edges justified *only* by user-forgotten episodes are left out: a fact
        whose every source was ``forget()``-ed must stop surfacing here too, or
        the graph would keep serving content L2 already refuses to return.

        ``as_of`` answers "what did we believe at T" and bypasses the cache:
        it reads the validity interval visible at T instead of the current
        one, a different answer by construction.
        """
        if not project_ids:
            return {}
        if as_of is not None:
            edges = self.semantic.load_subgraph(project_ids, current_only=True, at=as_of)[1]
            return self._build_adjacency(edges)
        signature = ",".join(sorted(project_ids))
        # Content-derived, not rowcount-derived: the graph mutates mostly by
        # UPDATE, not INSERT. close/retract flip valid_to (the row leaves the
        # current set), strengthen raises confidence, dispute flips
        # ``$.disputed`` — none change the row count.
        #
        # The meta component is a digest of the two keys that actually change
        # behaviour, not ``length(meta)``: length was blind to an equal-length
        # rewrite, and the reachable case is exactly the interesting one —
        # flipping ``disputed`` from absent/0 to 1 on an edge whose meta was
        # already the right length (``l3.py`` writes it with ``json_set``).
        # ``episode_ids`` is included because ``_build_adjacency`` drops an edge
        # whose sources were forgotten, and that is read from this list.
        marks = ",".join("?" * len(project_ids))
        agg = self.store.query_one(
            f"SELECT count(*) AS n, coalesce(total(confidence), 0) AS conf, "
            f"coalesce(sum(coalesce(json_extract(meta, '$.disputed'), 0)), 0) AS disputed_n, "
            f"coalesce(total(length(coalesce(json_extract(meta, '$.episode_ids'), ''))), 0) AS evidence_len "
            f"FROM l3_edges WHERE project_id IN ({marks}) AND valid_to IS NULL",
            list(project_ids),
        )
        stamp = (agg["n"], agg["conf"], agg["disputed_n"], agg["evidence_len"])
        # A forget/restore flips a source's visibility without adding an edge,
        # so edge content alone cannot invalidate the cache.
        forgotten_at_stamp = int(
            self.store.scalar(
                "SELECT count(*) FROM l2_episodes WHERE json_extract(meta, '$.forgotten_at') IS NOT NULL",
                default=0,
            )
        )
        stamp = (*stamp, forgotten_at_stamp)
        cache = self._adjacency_cache
        if cache is not None and cache[0] == stamp and cache[1] == signature:
            return cache[2]
        _, edges = self.semantic.load_subgraph(project_ids, current_only=True)
        adjacency = self._build_adjacency(edges)
        self._adjacency_cache = (stamp, signature, adjacency)
        return adjacency

    def _build_adjacency(self, edges: list[Edge]) -> dict[str, list[Edge]]:
        """Shared adjacency construction: drop lost-source edges, index both ends."""
        forgotten = set(self.episodic._forgotten_ids(itertools.chain.from_iterable(
            edge.meta.get("episode_ids") or () for edge in edges
        )))
        adjacency: dict[str, list[Edge]] = {}
        for edge in edges:
            if edge_lost_its_sources(edge, forgotten):
                continue
            adjacency.setdefault(edge.head_id, []).append(edge)
            adjacency.setdefault(edge.tail_id, []).append(edge)
        return adjacency

    def _visible_edges(self, edges: Iterable[Edge]) -> list[Edge]:
        """Drop edges whose every citing episode the user asked to forget.

        ``SemanticMemory.neighbors`` reads the table directly, so the deep path
        and the rewrite probe bypass :meth:`_adjacency`; this is the one place
        that keeps them consistent with it.
        """
        edges = list(edges)
        if not edges:
            return edges
        forgotten = set(self.episodic._forgotten_ids(itertools.chain.from_iterable(
            edge.meta.get("episode_ids") or () for edge in edges
        )))
        if not forgotten:
            return edges
        return [edge for edge in edges if not edge_lost_its_sources(edge, forgotten)]

    def _edge_traversable(self, relation: str, spec: Any) -> bool:
        allow = self.cfg.traversal_edge_allowlist
        if allow is not None and relation not in allow:
            return False
        return spec is not None or self.cfg.allow_unknown_relations

    def _vector_seeds(self, query: str, project_ids: Sequence[str], *, k: int) -> list[tuple[Entity, float]]:
        ords = self.semantic._entity_ordinals(project_ids)
        if not ords:
            return []
        qvec = self._embed(query)
        ranked = self.store.vectors.knn("l3_entity", qvec, k=k, allowed_rowids=ords)
        found = self.semantic.entity_by_ordinals(rowid for rowid, _ in ranked)
        out: list[tuple[Entity, float]] = []
        for rowid, distance in ranked:
            entity = found.get(int(rowid))
            similarity = 1.0 - distance
            # A negative cosine means "less alike than orthogonal": never a seed.
            if entity is None or similarity <= self.cfg.min_seed_similarity:
                continue
            out.append((entity, similarity))
        return out

    def _lexical_facts(
        self, query: str, project_ids: Sequence[str], *, limit: int
    ) -> list[tuple[Entity, float]]:
        match = fts_match_expression(query, tokenizer=self._tokenizer)
        if not match:
            return []
        marks = ",".join("?" * len(project_ids))
        rows = self.store.query(
            f"""SELECT e.*, bm25(l3_entities_fts) AS rank
                  FROM l3_entities_fts f JOIN l3_entities e ON e.entity_id = f.entity_id
                 WHERE l3_entities_fts MATCH ? AND e.project_id IN ({marks})
                 ORDER BY rank LIMIT ?""",
            (match, *project_ids, limit),
        )
        return [(self.semantic._entity_from_row(r), 0.85) for r in rows]

    def _estimate_tokens(self, result: SearchResult) -> int:
        total = 0
        for fact in result.facts:
            total += estimate_tokens(f"{fact.head.name} {fact.edge.relation} {fact.tail.name}")
        for ep in result.episodes:
            total += estimate_tokens(ep.episode.summary)
        return total

    def _apply_budget(self, result: SearchResult, budget: int) -> None:
        """Drop the lowest-ranked items until the estimate fits."""
        if budget <= 0:
            return
        while self._estimate_tokens(result) > budget and (result.episodes or result.facts):
            # Trim the weaker half first: episodes fade faster than facts.
            if len(result.episodes) > len(result.facts):
                result.episodes.pop()
            elif result.facts:
                result.facts.pop()
            else:
                result.episodes.pop()
            result.trimmed = True
        result.tokens_estimated = self._estimate_tokens(result)

    def _embed(self, text: str) -> list[float]:
        if self._cache is not None:
            return self._cache.embed_one(text)
        return self.embeddings.embed_one(text)


# ── utilities ───────────────────────────────────────────────────────────


def _without_nodes(graph: "CandidateGraph", drop: set[str]) -> "CandidateGraph":
    """A view of the candidate graph with some nodes removed.

    Used after redundancy suppression: the relations are re-verified against the
    surviving pool, because an edge to a dropped restatement must not be able to
    adopt anything on its behalf.
    """
    if not drop:
        return graph
    trimmed = CandidateGraph()
    trimmed.nodes = {mid: n for mid, n in graph.nodes.items() if mid not in drop}
    trimmed.seeds = [mid for mid in graph.seeds if mid not in drop]
    trimmed.edges = [
        e for e in graph.edges if e.a not in drop and e.b not in drop
    ]
    trimmed.truncated = graph.truncated
    trimmed.timed_out = graph.timed_out
    trimmed.timings_ms = dict(graph.timings_ms)
    return trimmed


def _pool_hits(graph: "CandidateGraph", episodic: EpisodicMemory) -> list[EpisodeHit]:
    """Candidate-graph nodes as ``EpisodeHit`` records with live retention.

    Seeds already carry a real similarity; expanded nodes have none, which is
    correct -- they were reached by structure. Retention is computed here rather
    than copied from the seed query so a structurally-reached memory is scored on
    the same decay basis as everything else.
    """
    now = episodic._now() if hasattr(episodic, "_now") else None
    out: list[EpisodeHit] = []
    for node in graph.ordered_nodes():
        episode = node.episode
        if episode is None:
            continue
        try:
            ret = episodic.compute(episode, now)
            retention = ret.retention
        except Exception:  # noqa: BLE001 - decay is advisory for selection
            retention = 0.0
        out.append(
            EpisodeHit(
                episode=episode,
                similarity=node.similarity,
                retention=retention,
                # ``score`` keeps its L2 meaning so a legacy consumer comparing
                # the two paths sees the same field. The forest's own value is
                # ``utility``, set from the serialization.
                score=node.similarity
                * (
                    episodic.cfg.retention_floor
                    + (1.0 - episodic.cfg.retention_floor) * retention
                ),
            )
        )
    return out


def rrf_fuse(
    lists: Iterable[Sequence[Any]],
    *,
    key: Callable[[Any], Any],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[Any]:
    """Reciprocal Rank Fusion over arbitrary ranked lists."""
    scores: dict[Any, float] = {}
    best: dict[Any, Any] = {}
    for idx, items in enumerate(lists):
        weight = weights[idx] if weights and idx < len(weights) else 1.0
        for rank, item in enumerate(items, start=1):
            item_key = key(item)
            scores[item_key] = scores.get(item_key, 0.0) + weight / (k + rank)
            if item_key not in best or getattr(item, "score", 0.0) > getattr(best[item_key], "score", 0.0):
                best[item_key] = item
    ordered = sorted(best.items(), key=lambda kv: -scores[kv[0]])
    return [item for _, item in ordered]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
