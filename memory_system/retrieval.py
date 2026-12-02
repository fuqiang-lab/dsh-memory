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

from .config import MemoryConfig
from .embedding import EmbeddingProvider
from .forest import LINK_ROLE, Candidate, Relation, select
from .l2 import EpisodeHit, EpisodicMemory
from .l3 import Edge, Entity, SemanticMemory
from .links import EpisodeLinker
from .storage import Store, json_loads
from .text import estimate_tokens, fts_match_expression, keywords

Mode = Literal["auto", "fast"]
QueryKind = Literal["point", "relational", "global", "temporal"]

#: Candidate-pool multiplier for the forest selector (see ``SearchOptions``).
FOREST_POOL = 4
#: Cost of opening an independent evidence chain, and the price of one unit of
#: relation uncertainty. The paper's exact-refinement values (§4.1). Both are
#: scores on the same scale as L2's ``similarity × retention``, which is why they
#: live in the same units and can be compared directly.
FOREST_KAPPA = 0.12
FOREST_LAMBDA = 0.1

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
    # Query-aware evidence forest (GraphMemix §3.5). Off by default: it changes
    # *which* memories come back, and that decision belongs to an explicit opt-in
    # until the measurement shows it beats point-wise selection.
    forest: bool = False
    # How many candidates per requested slot the forest may choose from. The
    # pool has to exceed k or the selector can only reorder, never recover.
    forest_pool: int = 4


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
    # Present only when ``SearchOptions.forest`` selected the L2 half; reports
    # what the selector chose (nodes, trusted edges, component count) so a caller
    # can tell "found more" from "reordered the same".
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

        # 1. L2 recall always (cheap, and the "what happened" half of recall).
        # ``include_archived`` stays False: a user-archived row must not come
        # back just because the caller widened the decay window.
        t0 = time.perf_counter()
        try:
            result.episodes = self.episodic.search(
                query,
                project_ids=project_ids,
                # The forest needs a *pool* to choose from, not the final cut: a
                # selector handed exactly k candidates can only reorder them. The
                # extra candidates cost one kNN with a larger k, no extra query.
                k=max(options.k_l2, FOREST_POOL * options.k_l2) if options.forest else options.k_l2,
                include_dormant=options.include_dormant,
                until=options.as_of,
            )
        except Exception as exc:  # noqa: BLE001 - recall must never break the turn
            result.degraded = f"l2_search_failed: {type(exc).__name__}: {exc}"
            result.episodes = []
        result.timings_ms["l2"] = round((time.perf_counter() - t0) * 1000, 2)

        if options.forest and result.episodes:
            t0 = time.perf_counter()
            try:
                self._apply_forest(result, options)
            except Exception as exc:  # noqa: BLE001 - selection is an enhancement
                # A forest that fails must not cost the caller its recall: the
                # point-wise list is already correct, just shorter-sighted.
                result.degraded = f"forest_failed: {type(exc).__name__}: {exc}"
                result.episodes = result.episodes[: options.k_l2]
            result.timings_ms["forest"] = round((time.perf_counter() - t0) * 1000, 2)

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
    def _apply_forest(self, result: SearchResult, options: SearchOptions) -> None:
        """Re-select the L2 half as an evidence forest instead of a ranked list.

        Node utility ``p_i`` is the score L2 already computed
        (``similarity × (0.2 + 0.8 × retention)``), so no model call and no extra
        scoring pass is involved. Relations come from ``l2_links`` -- typed
        structural facts ("same session", "written next door"), which stand in
        for the paper's LLM Evidence-Chain Verifier because they state the same
        kind of thing from data we already recorded.

        The pool is deliberately larger than ``k``: a selector handed exactly the
        final ``k`` could only reorder them, and the whole point is recovering a
        memory that point-wise ranking pushed out.
        """
        episodes = result.episodes
        if not episodes:
            return
        candidates = [Candidate(h.episode.memory_id, h.score) for h in episodes]
        scored_ids = [c.id for c in candidates]

        linker = self.links
        relations: list[Relation] = []
        if linker is not None:
            adjacency = linker.neighbours(scored_ids)
            seen: set[tuple[str, str]] = set()
            for memory_id, links in adjacency.items():
                for link in links:
                    other = link.dst_id if link.src_id == memory_id else link.src_id
                    if other not in scored_ids:
                        continue  # only relations inside the pool can be used
                    role = LINK_ROLE.get(link.kind)
                    if role is None:
                        continue
                    key = (memory_id, other) if memory_id <= other else (other, memory_id)
                    if key in seen:
                        continue
                    seen.add(key)
                    relations.append(Relation(a=memory_id, b=other, role=role, weight=link.weight))

        selection = select(
            candidates,
            relations,
            k=options.k_l2,
            kappa=FOREST_KAPPA,
            lam=FOREST_LAMBDA,
        )
        if not selection.nodes:
            result.episodes = episodes[: options.k_l2]
            return

        order = {memory_id: i for i, memory_id in enumerate(selection.nodes)}
        by_id = {h.episode.memory_id: h for h in episodes}
        # Serialize as the paper does (§A.5): highest-utility memory of each
        # component first, then its neighbours, so a reader sees the anchor before
        # the context recovered through it.
        picked = [by_id[m] for m in selection.nodes if m in by_id]
        picked.sort(key=lambda h: order.get(h.episode.memory_id, 0))
        for i, hit in enumerate(picked):
            hit.rank = i + 1
        result.episodes = picked
        result.forest = selection.to_dict()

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
