"""Query-relevant candidate subgraph discovery (GraphMemix §3.3, Eqs. 4-5).

Why this module exists
----------------------
A forest can only select what the pool contains. Recall previously ran L2's
``search`` with a ``k`` and handed the resulting list straight to the caller, so
"which memories are even candidates" was decided by the same single ranking that
was supposed to be replaced. This module separates the two steps the paper keeps
apart:

1. **Seed** -- multi-view retrieval. Every view is a route into the candidate
    set, so a memory reachable lexically but not by vector (or vice versa) is
    still reachable at all. ``s_i(q) = max_u sim(h(q), h(u))`` is max pooling,
    which is what makes "several routes" different from "several votes".
2. **Expand** -- from the seeds, walk ``E_schema ∪ E_sem`` for at most ``H``
    hops, then keep the best ``M`` by *retrieval order first, expansion order
    second*. The expansion exists to expose context that the seeds imply but
    that no similarity score would have surfaced.

Bounded by construction
-----------------------
Every quantity here is capped by config (``seed_l``, ``expand_h``,
``candidate_m``) or by wall clock (``graph_timeout_ms``). Nothing iterates the
whole store. That property is the point: the paper's lifecycle argument is that
query-time work must stay bounded while the archive grows, and a candidate graph
that scanned the archive would reintroduce the cost the forest is meant to avoid.

Relation sources
----------------
``E_schema`` comes from ``l2_links``: ``same_session`` (the paper's same_round)
and ``consecutive`` (consecutive_turn). ``E_sem`` is mutual k-NN -- an edge
exists only when ``i`` is in ``N_k(j)`` *and* ``j`` is in ``N_k(i)``. The
mutual condition is what the paper specifies and what keeps one hub memory from
dragging unrelated neighbours in: a one-sided neighbourhood is a similarity
claim, a mutual one is a neighbourhood.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .config import ForestConfig
from .l2 import (
    STATE_ACTIVE,
    STATE_DORMANT,
    Episode,
    EpisodeHit,
    EpisodicMemory,
)
from .links import KIND_CONSECUTIVE, KIND_SAME_SESSION, EpisodeLinker

#: Synthetic kind for a mutual-kNN edge. Lives in the forest's vocabulary
#: (``evidence.ROLE_FOR_KIND``) but never in ``l2_links.kind``: these edges are
#: computed per query over a bounded pool, not persisted.
KIND_SEMANTIC = "semantic_neighbor"


@dataclass(slots=True)
class GraphNode:
    """One candidate memory plus the evidence about why it is here.

    ``similarity`` is ``s_i(q)`` from Eq. 3 and is the only retrieval signal the
    forest sees; ``retrieval_rank`` preserves the order the view produced, which
    every tie-break downstream falls back on (paper: "retrieval order").
    """

    memory_id: str
    episode: Episode | None
    similarity: float
    views: tuple[str, ...] = ()
    retrieval_rank: int = 0
    #: How far from a seed this node was found. 0 = a seed itself.
    hops: int = 0

    @property
    def is_seed(self) -> bool:
        return self.hops == 0


@dataclass(slots=True)
class GraphEdge:
    """An undirected candidate-graph edge.

    Role and reliability are NOT decided here: this module only says the two
    memories are related and how. Whether that relation carries evidence is the
    Evidence-Chain Verifier's job (:mod:`memory_system.evidence`), which is the
    paper's separation between discovery (Eqs. 4-5) and trust (Eqs. 7-9).
    """

    a: str
    b: str
    kind: str
    weight: float
    #: ``schema`` or ``semantic``; kept separate from ``kind`` because the
    #: role mapping keys on the narrower kind while the ceiling keys on source.
    source: str = "schema"

    def key(self) -> tuple[str, str, str]:
        lo, hi = (self.a, self.b) if self.a <= self.b else (self.b, self.a)
        return (lo, hi, self.kind)


@dataclass(slots=True)
class CandidateGraph:
    """The bounded candidate subgraph ``C_q`` with its relation sets."""

    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: list[GraphEdge] = field(default_factory=list)
    seeds: list[str] = field(default_factory=list)
    truncated: bool = False
    timed_out: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.nodes)

    def ordered_nodes(self) -> list[GraphNode]:
        """Nodes in (retrieval rank, expansion order) -- the paper's order."""
        return sorted(
            self.nodes.values(),
            key=lambda n: (0 if n.is_seed else 1, n.retrieval_rank, n.memory_id),
        )

    def adjacency(self) -> dict[str, list[GraphEdge]]:
        out: dict[str, list[GraphEdge]] = {mid: [] for mid in self.nodes}
        for edge in self.edges:
            if edge.a in out:
                out[edge.a].append(edge)
            if edge.b in out and edge.b != edge.a:
                out[edge.b].append(edge)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": len(self.nodes),
            "seeds": len(self.seeds),
            "edges": len(self.edges),
            "edge_kinds": _count_by(self.edges, "kind"),
            "truncated": self.truncated,
            "timed_out": self.timed_out,
            "timings_ms": dict(self.timings_ms),
        }


def _count_by(edges: Iterable[GraphEdge], attr: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for edge in edges:
        key = getattr(edge, attr) or "?"
        out[key] = out.get(key, 0) + 1
    return out


# ── seeding ─────────────────────────────────────────────────────────────


def seed_pool(
    episodic: EpisodicMemory,
    query: str,
    project_ids: Sequence[str],
    *,
    cfg: ForestConfig,
    include_dormant: bool = False,
    until: str | None = None,
) -> tuple[list[EpisodeHit], bool]:
    """Multi-view seeds with ``s_i(q)`` resolved by max pooling.

    L2 already computes both views (vector kNN and FTS5) inside one
    ``search`` call, and its score blends retention with similarity. The forest
    needs the similarity itself, not the blended rank, so the pool is taken
    wide and the blended score is discarded -- ``hit.similarity`` is what the
    node utility consumes.

    Returns the hits and whether the caller's ``seed_l`` cut discarded anything
    (a wider pool was requested from L2 than is kept here).
    """
    if not query or not project_ids:
        return [], False
    # Over-fetch: L2's own floor and state filters run after its kNN, so asking
    # for exactly seed_l can return fewer, and expansion would then start from a
    # thin seed set. 3x is the same margin L2 uses internally for its own kNN.
    wide = max(cfg.seed_l * 3, cfg.seed_l + 12)
    hits = episodic.search(
        query,
        project_ids=list(project_ids),
        k=wide,
        include_dormant=include_dormant,
        until=until,
        # A pool build must not inflate access counts for memories the forest
        # may well drop; reinforcement happens once on the selection instead.
        reinforce=False,
    )
    truncated = len(hits) > cfg.seed_l
    return hits[: cfg.seed_l], truncated


# ── expansion ───────────────────────────────────────────────────────────


def build_candidate_graph(
    seeds: Sequence[EpisodeHit],
    *,
    episodic: EpisodicMemory,
    linker: EpisodeLinker | None,
    project_ids: Sequence[str],
    cfg: ForestConfig,
    seed_truncated: bool = False,
    query: str | None = None,
    include_dormant: bool = False,
) -> CandidateGraph:
    """Seed set -> bounded candidate graph (Eq. 5).

    ``C_q = TopM( R(L) ∪ N_Gdisc^{<=H}(R(L)) )`` with the ranking combining
    retrieval order and expansion order, which is exactly why seeds keep their
    original index while expanded nodes carry the hop that reached them.
    """
    started = time.perf_counter()
    graph = CandidateGraph(seeds=[h.episode.memory_id for h in seeds])
    graph.truncated = seed_truncated

    # ``s_i(q)`` for an expanded node. Eq. 3 defines it for every candidate as
    # ``max_u sim(h(q), h(u))``; only seeds got a real value here at first,
    # because expansion is what surfaces an otherwise unmatched memory. Leaving
    # ``s_i = 0`` was measured to be fatal: with ``alpha = 0.65`` an expansion's
    # blend is capped at ``(1-alpha) * v_i``, so every expanded node landed on
    # the same sub-kappa utility and the forest could never prefer structure
    # over a seed -- it degenerated to pointwise selection on the live store
    # (0 of 28 verified edges ever selected). Scoring the query against the
    # node restores the varying signal Eq. 3 assumes. One embed for the whole
    # pool: the query vector is computed once and reused for every expansion.
    query_vector: list[float] | None = None
    if query:
        try:
            query_vector = episodic.embed_summary(query)  # type: ignore[attr-defined]
        except Exception:
            # A provider failure must not fail recall; the floor support in
            # ``evidence.anchor_support`` still applies.
            query_vector = None

    # Node embeddings are needed for the mutual-kNN relation set. They come out
    # of the pool itself (one embed per pool member, already cached at the
    # provider level) rather than from a second store scan.
    vectors: dict[str, list[float]] = {}

    def add(hit: EpisodeHit, *, hops: int) -> None:
        memory_id = hit.episode.memory_id
        if memory_id in graph.nodes:
            return
        similarity = max(0.0, hit.similarity)
        if hops > 0 and query_vector is not None and similarity == 0.0:
            node_vector = _node_vector(hit.episode, episodic)
            if node_vector:
                from .embedding import cosine_similarity  # noqa: PLC0415 - lazy, optional path

                similarity = max(0.0, cosine_similarity(query_vector, node_vector))
        graph.nodes[memory_id] = GraphNode(
            memory_id=memory_id,
            episode=hit.episode,
            similarity=similarity,
            views=("hybrid",),
            retrieval_rank=len(graph.nodes),
            hops=hops,
        )

    for hit in seeds:
        add(hit, hops=0)

    # ── expansion over schema links ────────────────────────────────────
    t0 = time.perf_counter()
    if linker is not None and cfg.expand_h > 0:
        frontier = list(graph.seeds)
        visited = set(frontier)
        for hop in range(1, cfg.expand_h + 1):
            if not frontier:
                break
            if (time.perf_counter() - t0) * 1000 > cfg.graph_timeout_ms:
                graph.timed_out = True
                break
            neighbours = linker.neighbours(frontier)
            next_frontier: list[str] = []
            for src in frontier:
                for link in neighbours.get(src, ()):
                    other = link.dst_id if link.src_id == src else link.src_id
                    if other in visited:
                        continue
                    visited.add(other)
                    next_frontier.append(other)
            if not next_frontier:
                break
            # One batched read for the whole hop: a per-id ``l2.get`` would make
            # expansion N round trips, which is the cost the paper avoids.
            fetched = episodic.by_ids(next_frontier)
            # ``by_ids`` is project-agnostic, so the project scope has to be
            # enforced here. A link that crosses projects (a bad import, a
            # hand-written edge) would otherwise pull another project's memory
            # into the candidate pool -- and from there into the answer.
            allowed_projects = set(project_ids)
            # Same set ``l2.search`` admits: active always, dormant on request.
            allowed_states = {STATE_ACTIVE}
            if include_dormant:
                allowed_states.add(STATE_DORMANT)
            for memory_id in next_frontier:
                episode = fetched.get(memory_id)
                if episode is None or episode.superseded_by:
                    continue
                if episode.project_id not in allowed_projects:
                    continue
                # An expanded node has no similarity of its own *from the seed pass*: it was
# reached by structure, not by matching. Its ``s_i`` is filled in later from
# the query vector (Eq. 3), and its weight comes largely from the relation
# that admits it -- which is precisely the "low-ranked complementary evidence"
# the forest is supposed to recover.
                #
                # State filtering must happen *here* as well as in ``l2.search``:
                # expansion reads rows by id, which bypasses every filter the
                # search path applies. Without it a decayed memory linked to an
                # active one would be pulled into the pool -- and now that
                # expanded nodes carry a real ``s_i`` they can be selected, so
                # it would leak into the answer.
                #
                # Retention is computed live, exactly as ``search`` does it: the
                # ``state`` column is a cache that may lag by hours, so gating on
                # it would let a decayed memory back in until the next batch.
                retention = episodic.compute(episode)
                if retention.state not in allowed_states:
                    continue
                add(
                    EpisodeHit(
                        episode=episode, similarity=0.0, retention=0.0, score=0.0
                    ),
                    hops=hop,
                )
            frontier = next_frontier
    graph.timings_ms["expand"] = round((time.perf_counter() - t0) * 1000, 2)

    # ── cap at M, preferring seeds then retrieval order ─────────────────
    if len(graph.nodes) > cfg.candidate_m:
        kept = graph.ordered_nodes()[: cfg.candidate_m]
        keep_ids = {n.memory_id for n in kept}
        graph.nodes = {mid: n for mid, n in graph.nodes.items() if mid in keep_ids}
        # Re-rank so ``retrieval_rank`` stays dense and in the kept order.
        for rank, node in enumerate(graph.ordered_nodes()):
            node.retrieval_rank = rank
        graph.truncated = True

    # ── E_schema from recorded links ──────────────────────────────────
    t0 = time.perf_counter()
    pool_ids = list(graph.nodes)
    if linker is not None and len(pool_ids) > 1:
        _add_schema_edges(graph, linker.neighbours(pool_ids))
    graph.timings_ms["schema_edges"] = round((time.perf_counter() - t0) * 1000, 2)

    # ── E_sem from mutual k-NN inside the pool ────────────────────────
    t0 = time.perf_counter()
    if len(pool_ids) > 1:
        _add_semantic_edges(graph, episodic, cfg=cfg, cache=vectors)
    graph.timings_ms["semantic_edges"] = round((time.perf_counter() - t0) * 1000, 2)

    graph.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
    return graph


def _add_schema_edges(
    graph: CandidateGraph, adjacency: dict[str, list[Any]]
) -> None:
    """Record ``same_session`` / ``consecutive`` edges that fall inside the pool.

    Only links with *both* ends in the pool are kept: an edge to a memory the
    selector cannot choose is not a decision variable.
    """
    seen: set[tuple[str, str, str]] = set()
    for memory_id, links in adjacency.items():
        if memory_id not in graph.nodes:
            continue
        for link in links:
            other = link.dst_id if link.src_id == memory_id else link.src_id
            if other not in graph.nodes:
                continue
            kind = link.kind
            if kind not in (KIND_SAME_SESSION, KIND_CONSECUTIVE):
                continue
            edge = GraphEdge(
                a=memory_id, b=other, kind=kind, weight=float(link.weight), source="schema"
            )
            key = edge.key()
            if key in seen:
                continue
            seen.add(key)
            graph.edges.append(edge)


def _pairwise_similarity(
    ids: list[str], vectors: dict[str, list[float]]
) -> list[tuple[str, str, float]]:
    """Cosine similarity for every unordered pair of pool members.

    Two implementations with identical results: a numpy matmul when numpy is
    importable (the common case, ~50x faster), and a pure-Python loop
    otherwise. The pool is capped at ``candidate_m``, so this is O(M²) in a
    bounded quantity -- but M=48 is still 1128 pairs, and a per-pair Python call
    was measured at ~28 ms, i.e. the single largest stage of recall. Doing the
    same work as one BLAS call brings it to well under 1 ms.

    numpy is deliberately *optional*: this package's core has no required
    dependency, and a missing accelerator must cost speed, never correctness.
    """
    if len(ids) < 2:
        return []
    try:
        import numpy as np  # noqa: PLC0415 - optional accelerator, imported lazily
    except Exception:  # noqa: BLE001 - any import failure means "use the fallback"
        np = None

    if np is not None:
        try:
            matrix = np.asarray([vectors[mid] for mid in ids], dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            # A zero vector is the only case where normalising divides by zero;
            # clamping keeps it at zero similarity with everything, which is the
            # same answer the pure-Python path gives.
            norms[norms == 0.0] = 1.0
            normalised = matrix / norms
            sims = normalised @ normalised.T
            out: list[tuple[str, str, float]] = []
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    out.append((ids[i], ids[j], float(sims[i, j])))
            return out
        except Exception:  # noqa: BLE001 - fall through rather than fail recall
            pass

    from .embedding import cosine_similarity

    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            out.append((a, b, cosine_similarity(vectors[a], vectors[b])))
    return out


def _node_vector(episode: Episode, episodic: EpisodicMemory) -> list[float] | None:
    """The stored embedding for one memory, or ``None`` if it cannot be had.

    Used only to compute ``s_i(q)`` for an expanded node (Eq. 3). A failure here
    is not fatal: the caller keeps the floor support, so recall degrades to the
    pre-fix behaviour rather than breaking.
    """
    summary = episode.summary or ""
    if not summary:
        return None
    try:
        return episodic.embed_summary(summary)
    except Exception:  # noqa: BLE001 - provider failure must not fail recall
        return None


def _add_semantic_edges(
    graph: CandidateGraph,
    episodic: EpisodicMemory,
    *,
    cfg: ForestConfig,
    cache: dict[str, list[float]],
) -> None:
    """Mutual k-NN over the pool: ``i ∈ N_k(j) AND j ∈ N_k(i)`` (Eq. 4).

    Computed in the pool rather than over the store, so the cost is O(M^2) in
    the *bounded* pool size and independent of the archive.
    """
    ids = list(graph.nodes)
    if len(ids) < 2:
        return
    for memory_id, node in graph.nodes.items():
        if memory_id in cache:
            continue
        episode = node.episode
        if episode is None:
            continue
        try:
            cache[memory_id] = episodic._embed(episode.summary or "")
        except Exception:  # noqa: BLE001 - an embedding failure must not fail recall
            continue
    known = [mid for mid in ids if mid in cache]
    if len(known) < 2:
        return

    k = max(1, min(cfg.knn_k, len(known) - 1))
    # Neighbour lists are cut at k with a deterministic tie-break (higher
    # similarity, then memory id) so the mutual test is reproducible.
    neighbours: dict[str, list[tuple[float, str]]] = {mid: [] for mid in known}
    similarity: dict[tuple[str, str], float] = {}
    for a, b, sim in _pairwise_similarity(known, cache):
        if sim < cfg.knn_min_similarity:
            continue
        lo, hi = (a, b) if a < b else (b, a)
        similarity[(lo, hi)] = sim
        neighbours[a].append((sim, b))
        neighbours[b].append((sim, a))

    nearest: dict[str, set[str]] = {}
    for mid, pairs in neighbours.items():
        pairs.sort(key=lambda pair: (-pair[0], pair[1]))
        nearest[mid] = {other for _, other in pairs[:k]}

    for (lo, hi), sim in similarity.items():
        # One-sided: the edge exists only when both lists contain each other.
        if hi not in nearest.get(lo, ()) or lo not in nearest.get(hi, ()):
            continue
        graph.edges.append(
            GraphEdge(a=lo, b=hi, kind=KIND_SEMANTIC, weight=sim, source="semantic")
        )