"""Evidence utility and activation costs (GraphMemix §3.4, Eqs. 6-10).

The paper computes two things here with LLM calls:

* a **node verifier** producing ``v_i(q)``, the degree to which a memory
  independently supports the question;
* an **Evidence-Chain Verifier** producing, per candidate, the best anchor, an
  incremental-support score, and one of six roles.

This module keeps the *structure* of both and makes the model pluggable. That is
the only defensible choice for a recall path that must answer inside a tool
call: the paper's own numbers come from an offline evaluation run, while recall
here is on the critical path of every turn.

What replaces the model by default is **typed data the store already recorded**:

===============  ==========================================================
paper            here
===============  ==========================================================
``v_i(q)``       structural support: a memory with an independent similarity
                 signal keeps it; one reached only by expansion has none
ECV role         read off the link kind plus the similarity gap between the
                 two memories and their temporal order
``s_inc``        how much NEW information the candidate carries beyond the
                 anchor, estimated as ``1 - similarity`` damped by role
===============  ==========================================================

The conservative direction is deliberate. A wrong ``corroboration`` admits a
redundant memory and makes the forest strictly worse than top-K; a wrong
``irrelevant`` merely keeps the pool honest. So every judgement that cannot be
justified defaults to a non-positive role, and only the three positive roles can
ever contribute structural gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .candidate_graph import KIND_SEMANTIC, CandidateGraph, GraphEdge
from .config import ForestConfig
from .forest import (
    ROLE_CLARIFICATION,
    ROLE_CONFLICT,
    ROLE_CORROBORATION,
    ROLE_IRRELEVANT,
    ROLE_NEW_FACT,
    ROLE_REDUNDANT,
    Candidate,
    Relation,
)
from .links import KIND_CONSECUTIVE, KIND_SAME_SESSION

#: ``l2_links.kind`` / candidate-graph kind -> ECV role vocabulary.
#:
#: Both schema kinds assert a *provenance* relation ("written in one session",
#: "written next to it"), never a semantic one. So neither can claim
#: ``new_fact`` or ``clarification`` on its own: that would be inferring content
#: from structure. ``same_session`` is the weaker claim of the two about what a
#: neighbour adds, because a session is a wide container -- it becomes
#: ``corroboration`` only once the similarity check in :func:`role_for_edge`
#: agrees the two are about the same thing.
ROLE_FOR_KIND = {
    KIND_SAME_SESSION: ROLE_CORROBORATION,
    KIND_CONSECUTIVE: ROLE_CLARIFICATION,
    KIND_SEMANTIC: ROLE_CLARIFICATION,
}

#: Reliability ceiling per kind (paper's ``w_schema``). Read from config so the
#: forest's ceilings are tunable without touching link-writing weights.
CEILING_ATTR = {
    KIND_SAME_SESSION: "schema_ceiling_same_session",
    KIND_CONSECUTIVE: "schema_ceiling_consecutive",
    KIND_SEMANTIC: "schema_ceiling_semantic",
}


# ── §3.4 direct node utility (Eq. 6) ────────────────────────────────────


def sigmoid(x: float) -> float:
    """Numerically stable logistic."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def node_utility(
    similarity: float,
    support: float,
    *,
    cfg: ForestConfig,
) -> float:
    """``p_i(q) = σ(τ[α·s_i + (1−α)·v_i − δ])`` (Eq. 6).

    ``similarity`` is ``s_i`` from the candidate graph, ``support`` is ``v_i``.
    The sigmoid is not cosmetic: without it a memory found only by expansion
    (``s_i = 0``) would always score below κ and could never be adopted, so the
    whole "recover low-ranked evidence" behaviour would be unreachable.
    """
    blend = cfg.alpha * similarity + (1.0 - cfg.alpha) * support
    return sigmoid(cfg.tau * (blend - cfg.delta))


def structural_support(similarity: float, *, is_seed: bool, cfg: ForestConfig) -> float:
    """The default ``v_i``: what the retrieval signal alone supports.

    A seed has its own similarity, so its support is that similarity -- it
    matched the question on its own. An expanded node matched nothing directly,
    so without further information its support is the config floor.

    **The floor alone is not enough**, and this was measured rather than
    assumed. Giving *every* expanded node the same floor makes ``p_i`` bimodal
    (seeds ~0.89, expansions ~0.07). Because every selected node occupies a κ
    slot, the solver then has to choose between a seed worth ``p−κ ≈ 0.77`` and
    a partner worth ``p−κ+B_e ≤ 0.19`` -- and the seed always wins. The paper's
    central mechanism (a low-ranked memory is retained *because* an edge adopts
    it) becomes unreachable arithmetic, no matter how the solver is written.

    The paper does not hit this because its node verifier scores every candidate
    against the question on one listwise pass, producing a narrow band where
    structure decides the ordering. :func:`anchor_support` reconstructs that
    band from structure: an expanded node inherits the explaining power of the
    anchor that reached it.
    """
    if is_seed:
        return max(similarity, cfg.structural_support_floor)
    return cfg.structural_support_floor


def anchor_support(
    similarity: float,
    *,
    is_seed: bool,
    anchor_similarity: float | None,
    anchor_weight: float,
    cfg: ForestConfig,
) -> float:
    """``v_i`` for a node, using the anchor that explains it when there is one.

    For a seed this is unchanged (:func:`structural_support`): it matched the
    question on its own. For an expanded node the support is how well the chosen
    anchor explains it::

        v_i = (1 - alpha) · anchor_similarity · anchor_weight

    Two factors, each doing a specific job:

    * ``anchor_similarity · anchor_weight`` -- how strong the evidence chain
      reaching this node is. A trustworthy link from a closely matching anchor
      scores high; an unreliable link from a marginal one scores low. That is
      the discriminating signal the constant floor threw away.
    * ``anchor_support_gain`` and the ceiling below -- they map that product into
      the band ``[floor, ceiling]``, where the ceiling is the largest support
      that still keeps ``p < κ`` (see :attr:`ForestConfig.anchor_support_ceiling`).

Why a band and not a plain multiplication. Two failure modes were measured, in
opposite directions:

* ``v_i = anchor_similarity · anchor_weight`` with no ceiling: a perfect anchor
  (1.0) over a reliable link (0.9) gave the child support 0.9, i.e.
  ``p = 0.197`` -- *above* κ. The child then cleared the opening cost on its
  own, became an independent chain, and the solver dropped its anchor to save a
  slot. Observed as a "recovered" context with ``edges: []`` and its anchor
  absent from the result: exactly the structure the forest exists to express.
* ``v_i = (1 - alpha) · …``: the product can never exceed 0.35 for realistic
  inputs, so ``max(floor, …)`` clamped every expansion to the identical floor
  value again -- reintroducing the flat utility that made the forest degenerate.

So the invariant is: an expanded node's ``p`` stays below κ, meaning it can only
be retained by being adopted through its edge (the paper's accounting, not a
tuning choice), while still varying enough to order one chain against another.
    """
    if is_seed:
        return structural_support(similarity, is_seed=True, cfg=cfg)
    if anchor_similarity is None:
        return cfg.structural_support_floor
    strength = max(anchor_similarity, 0.0) * min(max(anchor_weight, 0.0), 1.0)
    ceiling = cfg.anchor_support_ceiling
    floor = cfg.structural_support_floor
    if ceiling <= floor:
        return floor
    # Map strength in [0, 1] onto the band. Linear, because "how good is the
    # chain" needs no compression: the interesting range is already narrow.
    scaled = floor + (ceiling - floor) * min(max(strength, 0.0), 1.0)
    return min(max(scaled, floor), ceiling)


# ── §3.4 role gating and edge reliability (Eqs. 7-9) ────────────────────


@dataclass(slots=True)
class VerifiedEdge:
    """One anchor-conditioned relation that survived role gating."""

    anchor_id: str
    node_id: str
    role: str
    incremental: float  # s_inc in [0, 1]
    weight: float       # w_e = w_schema * s_inc / s_max
    kind: str

    @property
    def cost(self) -> float:
        return -math.log(min(max(self.weight, 1e-9), 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "node_id": self.node_id,
            "role": self.role,
            "incremental": round(self.incremental, 4),
            "weight": round(self.weight, 4),
            "kind": self.kind,
        }


def role_for_edge(
    edge: GraphEdge,
    *,
    anchor_similarity: float,
    node_similarity: float,
    node_hops: int,
    cfg: ForestConfig,
) -> str:
    """Classify one eligible edge into an ECV role.

    The rules, in the order they are checked:

    1. **redundant** -- the two memories are near-identical (``redundant_similarity``
       and above). Adding the neighbour would spend a slot restating the anchor.
    2. **irrelevant** -- neither end is about the question: the expanded node has
       no similarity of its own and the anchor is itself weak.
    3. Otherwise the kind's base role, downgraded to ``irrelevant`` when the
       similarity gap is too large for the two to be about the same subject.

    ``conflict`` is deliberately *not* assigned here. In this store a conflict is
    a fact-level judgement (``l3_edges.meta.disputed``, or two valid-interval
    facts for one entity); inferring it from an embedding distance would guess.
    :func:`facts_disputed` exposes the real signal for a caller that has it.
    """
    a_sim = max(anchor_similarity, 0.0)
    n_sim = max(node_similarity, 0.0)

    # 1. near-duplicate: one of them restates the other.
    if max(a_sim, n_sim) >= cfg.redundant_similarity and min(a_sim, n_sim) >= (
        cfg.redundant_similarity * 0.8
    ):
        return ROLE_REDUNDANT

    base = ROLE_FOR_KIND.get(edge.kind, ROLE_IRRELEVANT)

    # 2. nothing anchors it: an expanded node whose anchor is itself marginal.
    if node_hops > 0 and n_sim == 0.0 and a_sim < cfg.delta:
        return ROLE_IRRELEVANT

    # 3. the pair must plausibly be about the same subject. When the node is not
    # about the question at all (reached structurally, so ``n_sim`` is 0 or a
    # rounding artefact of it) the *anchor* must carry it -- that is the whole
    # point of adoption, and it is what the paper's §4.4.1 recovers.
    #
    # The threshold here used to be ``n_sim > 0.0``, which made the two cases
    # disagree: an exact 0 let the anchor carry the node, while 0.0007 (the same
    # statement, with float noise from scoring a distant summary) silenced the
    # edge. Measured consequence: a same-session neighbour sharing no query
    # concept produced ``role=irrelevant`` and ``w=0``, so the edge was dropped
    # and the context was never recoverable. ``near_zero`` makes the two
    # consistent.
    near_zero = n_sim <= cfg.relevant_similarity * 0.05
    weaker = a_sim if near_zero else min(a_sim, n_sim)
    if weaker < cfg.relevant_similarity:
        return ROLE_IRRELEVANT

    return base


def edge_reliability(
    kind: str, incremental: float, *, cfg: ForestConfig, s_max: float = 1.0
) -> float:
    """``w_e = w_schema · s_inc / s_max`` (Eq. 9), clamped to (0, 1]."""
    ceiling = getattr(cfg, CEILING_ATTR.get(kind, "schema_ceiling_consecutive"), 0.5)
    if s_max <= 0:
        return 0.0
    return min(ceiling, ceiling * (incremental / s_max))


def incremental_support(
    edge: GraphEdge,
    *,
    anchor_similarity: float,
    node_similarity: float,
    role: str,
    cfg: ForestConfig,
) -> float:
    """``s_inc``: how much NEW information the node adds beyond the anchor.

    Without a model this is ``1 − cosine`` between the two, i.e. the readable
    proxy for "how much this differs from what the anchor already says". It is
    then damped per role, because the roles make different claims about whether
    difference is useful: a corroboration restating a fact is valuable *because*
    it is not different, while a clarification is valuable only when it is.
    """
    if edge.source == "semantic":
        # ``edge.weight`` IS the cosine for semantic edges.
        overlap = min(max(edge.weight, 0.0), 1.0)
    else:
        # Schema edges carry no similarity of their own; use the weaker endpoint
        # as the best available statement of how alike the pair is.
        overlap = min(max(anchor_similarity, 0.0), max(node_similarity, 0.0)) if node_similarity else max(anchor_similarity, 0.0)
    novelty = 1.0 - overlap

    if role == ROLE_CORROBORATION:
        # An independent source agreeing is the evidence; novelty is not what
        # makes it valuable, so it is not penalised either. The floor is 0.6
        # rather than 1.0 on purpose: with ``w = ceiling * inc`` a corroboration
        # at inc=0.5 lands on w=0.45, and the adoption condition
        # (p_x >= lam * c_e, see :func:`can_adopt`) then fails -- a same-session
        # neighbour could never be adopted, which would make every session link
        # inert. inc >= 0.6 clears lam=0.1 and keeps a margin for lam=0.15.
        return max(0.6, novelty)
    if role == ROLE_CLARIFICATION:
        # Only useful to the extent it actually says something new.
        return novelty
    if role == ROLE_NEW_FACT:
        return max(novelty, 0.5)
    return 0.0


def suppress_redundant(
    candidates: Sequence[Candidate], graph: CandidateGraph, *, cfg: ForestConfig
) -> tuple[list[Candidate], list[tuple[str, str]]]:
    """Drop candidates that merely restate a higher-utility candidate.

    Role gating stops a redundant pair from being joined by a *positive* edge,
    but that alone is not enough: two near-identical memories each clear κ on
    their own utility, so the solver happily accepts them as two independent
    chains and the answer spends a slot on a restatement. The paper's whole
    motivation for structure is avoiding exactly that ("overselect
    near-duplicates"), and its node utility comes from a listwise verifier that
    already sees the pool and can say so.

    Without a verifier the signal is the pool's own similarity matrix, so the
    rule is: in descending utility order, keep a candidate unless it duplicates
    something already kept.

    **Why the naive version was wrong.** Comparing every candidate against every
    kept one cascades: in a store whose memories share a template (which real
    work logs do -- "deployed X", "fixed Y" in the same session), A duplicates B,
    B duplicates C, and a single pass silently collapses a whole session to one
    memory. That destroys the very anchors later edges need, and it made recall
    return 4 items out of 20 candidates on an 8k store. Two guards fix it:

    * **Only seeds compete for suppression.** An expanded node was reached
      *because* a link said it is adjacent context; dropping it here would
      discard the relation that justified expansion. Suppression is about the
      pool's own redundancy, not about pruning context.
    * **Union-find clusters, one survivor each.** Redundancy is transitive by
      nature, so the pool is partitioned into clusters of mutually-close nodes
      and exactly one member (highest utility, then earliest retrieval) survives
      each cluster. That is deterministic and cannot cascade past a cluster.
    """
    if len(candidates) < 2:
        return list(candidates), []

    by_id = {c.id: c for c in candidates}
    # Which candidates are reachable *only* from a given anchor. A cluster winner
    # that is nobody's anchor strands its children: they sit below κ (they are
    # expanded nodes) and the solver then cannot keep them at all. Measured on a
    # store where four seeds were near-identical: the winner was picked by memory
    # id, the lone anchor was suppressed, and the linked-but-distant context it
    # carried became unselectable -- the forest lost the structure it exists for.
    anchors_of: dict[str, set[str]] = {}
    anchor_strength: dict[str, float] = {}
    for edge in graph.edges:
        if edge.a not in by_id or edge.b not in by_id:
            continue
        # An edge joining a seed to an expanded node is the "this node
        # introduces that one" case: the expanded end cannot survive without
        # the seed end. Seed-to-seed and expansion-to-expansion edges do not
        # make either end load-bearing in that sense.
        a_seed = graph.nodes[edge.a].is_seed
        b_seed = graph.nodes[edge.b].is_seed
        if a_seed == b_seed:
            continue
        anchor = edge.a if a_seed else edge.b
        child = edge.b if a_seed else edge.a
        anchors_of.setdefault(anchor, set()).add(child)
        # Among duplicate seeds that both reach the same child, the one holding
        # the stronger relation is the one whose removal would cost the most: a
        # ``same_session`` link is a real claim of shared work, a ``consecutive``
        # one only says one followed the other.
        strength = float(
            getattr(cfg, CEILING_ATTR.get(edge.kind, "schema_ceiling_consecutive"), 0.5)
        )
        anchor_strength[anchor] = anchor_strength.get(anchor, 0.0) + strength
    # Redundancy clusters from semantic edges at or above the threshold. Schema
    # ("same session") links are not used: they say nothing about content.
    parent = {c.id: c.id for c in candidates}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in graph.edges:
        if edge.kind != KIND_SEMANTIC or edge.weight < cfg.redundant_similarity:
            continue
        if edge.a not in parent or edge.b not in parent:
            continue
        # An expanded node is never merged: see the docstring.
        if not (graph.nodes[edge.a].is_seed and graph.nodes[edge.b].is_seed):
            continue
        ra, rb = find(edge.a), find(edge.b)
        if ra != rb:
            parent[ra] = rb

    clusters: dict[str, list[str]] = {}
    for memory_id in parent:
        if memory_id in by_id and graph.nodes[memory_id].is_seed:
            clusters.setdefault(find(memory_id), []).append(memory_id)

    order = {c.id: i for i, c in enumerate(candidates)}
    # Everything that is not a seed survives untouched; seeds are then resolved
    # one cluster at a time, so no suppression can ever reach an expanded node.
    survivors: set[str] = {
        c.id for c in candidates if not graph.nodes[c.id].is_seed
    }
    dropped: list[tuple[str, str]] = []
    for members in clusters.values():
        # Ordering: "does this member carry evidence" comes *first*, then utility,
        # then how strong that evidence is, then retrieval position.
        #
        # Why the anchor test outranks utility, rather than only breaking ties.
        # Within a redundancy cluster the members are near-duplicates by
        # construction (semantic similarity >= ``redundant_similarity``), so
        # their utilities differ only slightly -- 0.835..0.937 across the whole
        # admitted similarity band. But the *consequence* of the choice is
        # asymmetric: keeping a marginally better-scoring twin loses nothing
        # (the twin says the same thing), while dropping the only member that
        # anchors an expanded node strands that child permanently -- it sits
        # below κ with no edge to ride and can never be selected. Measured: with
        # utility first, a 0.95 twin suppressed the 0.80 anchor and its child
        # became unreachable.
        winner = min(
            members,
            key=lambda mid: (
                -len(anchors_of.get(mid, ())),
                -by_id[mid].utility,
                -anchor_strength.get(mid, 0.0),
                order.get(mid, 1 << 30),
                mid,
            ),
        )
        survivors.add(winner)
        for other in members:
            if other != winner:
                dropped.append((other, winner))

    kept = [c for c in candidates if c.id in survivors]
    dropped.sort(key=lambda pair: order.get(pair[0], 1 << 30))
    return kept, dropped


def can_adopt(node_utility_value: float, weight: float, *, cfg: ForestConfig) -> bool:
    """Whether an edge can "adopt" a node into an existing evidence chain.

    This is the algebraic heart of Eq. 12, and it is easy to get backwards.
    Adopting node ``x`` through edge ``e`` changes the objective by::

        (p_x − κ) + B_e      where B_e = κ − λ·c_e
        = p_x − λ·c_e
        = p_x + λ·log(w_e)

    **κ cancels.** Adopting a memory does not depend on the opening cost at all;
    it depends only on whether the node's own utility pays for the relation's
    uncertainty. That is why ``B_e > 0`` alone is not the test the solver needs
    -- Kruskal keeps edges by ``B_e``, but whether the *node* rides along is
    decided by this inequality. Getting it wrong in either direction is silent:
    too permissive and redundant context floods in, too strict and every link
    becomes inert.

    Exposed rather than inlined so the condition can be asserted directly in
    tests and reported per edge for explainability.
    """
    if weight <= 0.0:
        return False
    cost = -math.log(min(max(weight, 1e-9), 1.0))
    return node_utility_value >= cfg.lam * cost


# ── verified edge set ───────────────────────────────────────────────────


def verify_edges(graph: CandidateGraph, *, cfg: ForestConfig) -> list[VerifiedEdge]:
    """Build ``E_trust`` (Eq. 8): role-gated, anchor-conditioned relations.

    Each candidate keeps at most the one anchor that best explains it -- the
    paper's "only the best anchor edge with a positive score is retained". The
    consequence matters: a node reachable from three anchors contributes one
    edge, so the forest cannot inflate its structural gain by re-citing the same
    evidence through several parents.

    Checked in order of anchor quality (higher similarity first, then memory id
    for determinism), so "best anchor" is a total order rather than whichever
    link the link table happened to return first.

    Two passes, because the adoption test needs the node's own utility and that
    utility now depends on the anchor it was reached from. Pass 1 picks the best
    surviving edge per node under the *floor* utility (a lower bound, so no edge
    that could ever be adopted is discarded); pass 2 recomputes ``p_i`` with
    :func:`anchor_support` and re-applies the adoption test against the real
    value. Doing it in one pass would test adoption against a utility the
    objective does not use, which is exactly how a silent disagreement between
    "which edges exist" and "which nodes are worth a slot" appears.
    """
    by_id = graph.nodes
    adjacency = graph.adjacency()
    provisional: dict[str, VerifiedEdge] = {}

    for node_id, node in by_id.items():
        n_sim = node.similarity
        # Lower bound on ``p_i``: the constant-floor support. An edge that fails
        # adoption here can still pass once the anchor raises the node's
        # support, so this pass only *excludes* on the roles and on a floor
        # utility, never on the final one.
        floor_p = node_utility(
            n_sim, structural_support(n_sim, is_seed=node.is_seed, cfg=cfg), cfg=cfg
        )
        edges = adjacency.get(node_id, [])
        if not edges:
            continue
        scored: list[tuple[float, float, str, GraphEdge]] = []
        for edge in edges:
            other = edge.b if edge.a == node_id else edge.a
            peer = by_id.get(other)
            if peer is None:
                continue
            # Rank by anchor similarity first, then by the edge's own schema
            # ceiling. The second key matters because an expanded node is often
            # reachable from several anchors whose similarities are identical
            # (a flat lexical sweep makes them all 0.9), and a ``same_session``
            # link is a stronger statement than a ``consecutive`` one. Without
            # it the winner is decided by memory id, which is arbitrary.
            ceiling = float(
                getattr(cfg, CEILING_ATTR.get(edge.kind, "schema_ceiling_consecutive"), 0.5)
            )
            scored.append((peer.similarity, ceiling, other, edge))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

        chosen: VerifiedEdge | None = None
        for anchor_sim, _ceiling, anchor_id, edge in scored:
            anchor = by_id.get(anchor_id)
            if anchor is None:
                continue
            if anchor.hops > node.hops:
                continue
            role = role_for_edge(
                edge,
                anchor_similarity=anchor_sim,
                node_similarity=n_sim,
                node_hops=node.hops,
                cfg=cfg,
            )
            if role not in (ROLE_NEW_FACT, ROLE_CLARIFICATION, ROLE_CORROBORATION):
                continue
            inc = incremental_support(
                edge,
                anchor_similarity=anchor_sim,
                node_similarity=n_sim,
                role=role,
                cfg=cfg,
            )
            if inc <= 0.0:
                continue
            weight = edge_reliability(edge.kind, inc, cfg=cfg)
            if weight <= 0.0:
                continue
            if not can_adopt(floor_p, weight, cfg=cfg):
                continue
            chosen = VerifiedEdge(
                anchor_id=anchor_id,
                node_id=node_id,
                role=role,
                incremental=inc,
                weight=weight,
                kind=edge.kind,
            )
            break
        if chosen is not None:
            provisional[node_id] = chosen

    # Second pass: the real utility, now anchor-aware, re-tested for adoption.
    final: list[VerifiedEdge] = []
    for node_id, edge in provisional.items():
        node = by_id[node_id]
        anchor = by_id.get(edge.anchor_id)
        if anchor is None:
            continue
        support = anchor_support(
            node.similarity,
            is_seed=node.is_seed,
            anchor_similarity=anchor.similarity,
            anchor_weight=edge.weight,
            cfg=cfg,
        )
        real_p = node_utility(node.similarity, support, cfg=cfg)
        if not can_adopt(real_p, edge.weight, cfg=cfg):
            continue
        final.append(edge)
    return final


def facts_disputed(edge_disputed: bool) -> str:
    """Role for a relation the L3 layer already marked disputed.

    Exposed so a caller holding the fact-level signal can pass it through
    instead of letting a distance guess at it. ``conflict`` earns no structural
    credit by design (paper: "role gating determines whether an edge carries
    positive incremental semantics").
    """
    return ROLE_CONFLICT if edge_disputed else ROLE_IRRELEVANT


# ── pluggable model verifier ────────────────────────────────────────────


class ModelVerifier(Protocol):
    """Injection point for the paper's two listwise model calls.

    Implementations receive the canonical candidate descriptions and return
    scores/roles. Recall never *requires* one: when absent, or when a call
    fails, :func:`structural_support` and :func:`verify_edges` stand in. Keeping
    the protocol here rather than calling a host model directly is what lets the
    recall path stay synchronous and fast.
    """

    def verify_nodes(self, query: str, candidates: Sequence[dict[str, Any]]) -> dict[str, float]:
        ...

    def verify_edges(
        self, query: str, anchors: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ...


def candidates_from_graph(
    graph: CandidateGraph,
    *,
    cfg: ForestConfig,
    verified: Sequence[VerifiedEdge] | None = None,
) -> list[Candidate]:
    """Graph -> the forest solver's ``Candidate`` list, with ``p_i`` applied.

    When ``verified`` edges are supplied, an expanded node's support is derived
    from the anchor that explains it (:func:`anchor_support`), which is what
    keeps ``p_i`` in a band where structure can change the outcome. Without them
    every expansion falls back to the same floor -- usable, but the forest then
    degenerates toward pointwise selection.
    """
    anchor_of = {v.node_id: v for v in (verified or ())}
    out: list[Candidate] = []
    for node in graph.ordered_nodes():
        edge = anchor_of.get(node.memory_id)
        anchor_similarity = None
        anchor_weight = 0.0
        if edge is not None:
            anchor = graph.nodes.get(edge.anchor_id)
            if anchor is not None:
                anchor_similarity = anchor.similarity
                anchor_weight = edge.weight
        support = anchor_support(
            node.similarity,
            is_seed=node.is_seed,
            anchor_similarity=anchor_similarity,
            anchor_weight=anchor_weight,
            cfg=cfg,
        )
        out.append(
            Candidate(
                id=node.memory_id,
                utility=node_utility(node.similarity, support, cfg=cfg),
            )
        )
    return out


def relations_from_verified(verified: Sequence[VerifiedEdge]) -> list[Relation]:
    """Verified edges -> the forest solver's ``Relation`` list.

    The solver expects an (a, b) pair per relation; the anchor-conditioned
    direction is kept in ``VerifiedEdge`` for reporting, because the solver's
    forest is undirected -- an evidence chain is a set, not an arrow.
    """
    return [
        Relation(a=v.anchor_id, b=v.node_id, role=v.role, weight=v.weight)
        for v in verified
    ]