"""Evidence utility and role gating (``memory_system.evidence``, §3.4).

The properties pinned here are the ones that silently break the forest while
still returning a plausible answer:

1. **A structurally-reached node must not clear kappa on its own.** If it does,
   the pool becomes "whatever expansion found" and the edge-based accounting the
   paper rests on never engages.
2. **Redundancy earns no structural credit.** A near-duplicate admitted as
   ``corroboration`` makes the forest strictly worse than top-K.
3. **``w_e`` falls with incremental support and never exceeds its ceiling.**
   ``c_e = -log w_e`` inverts the sign of any mistake here, so a wrong direction
   would pay the forest for its least trustworthy relations.
4. **``lam`` large enough collapses the forest to point-wise top-K.** The
   behavioural check that the objective is parameterised the way the paper says
   (it is ``lam``, not ``kappa``: raising ``kappa`` makes structure *more*
   attractive because a trusted edge saves one opening cost).
"""

from __future__ import annotations

import math

import pytest

from memory_system.candidate_graph import (
    KIND_SEMANTIC,
    CandidateGraph,
    GraphEdge,
    GraphNode,
)
from memory_system.config import ForestConfig
from memory_system.evidence import (
    ROLE_FOR_KIND,
    VerifiedEdge,
    can_adopt,
    candidates_from_graph,
    edge_reliability,
    incremental_support,
    node_utility,
    relations_from_verified,
    role_for_edge,
    sigmoid,
    structural_support,
    suppress_redundant,
    verify_edges,
)
from memory_system.forest import (
    ROLE_CLARIFICATION,
    ROLE_CORROBORATION,
    ROLE_IRRELEVANT,
    ROLE_REDUNDANT,
    Candidate,
    select,
)
from memory_system.links import KIND_CONSECUTIVE, KIND_SAME_SESSION


def _node(mid: str, sim: float, hops: int = 0) -> GraphNode:
    return GraphNode(
        memory_id=mid, episode=None, similarity=sim, retrieval_rank=0, hops=hops
    )


def _graph(nodes, edges) -> CandidateGraph:
    g = CandidateGraph()
    for node in nodes:
        g.nodes[node.memory_id] = node
    g.edges = list(edges)
    return g


# ── 1. kappa must remain unreachable for a structurally-reached node ─────


def test_expanded_node_cannot_clear_kappa_alone() -> None:
    """An expansion-only node scores below ``kappa`` without an edge."""
    cfg = ForestConfig()
    p = node_utility(0.0, structural_support(0.0, is_seed=False, cfg=cfg), cfg=cfg)
    assert p < cfg.kappa, f"expanded node p={p} must be < kappa={cfg.kappa}"


def test_seed_with_strong_similarity_clears_kappa_alone() -> None:
    """A real match is usable on its own -- otherwise nothing is ever a seed."""
    cfg = ForestConfig()
    p = node_utility(0.85, structural_support(0.85, is_seed=True, cfg=cfg), cfg=cfg)
    assert p > cfg.kappa


def test_node_utility_is_monotone_in_similarity() -> None:
    cfg = ForestConfig()
    scores = [
        node_utility(s, structural_support(s, is_seed=True, cfg=cfg), cfg=cfg)
        for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    assert scores == sorted(scores)


def test_sigmoid_is_stable_at_extremes() -> None:
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0, abs=1e-12)
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_suppression_does_not_cascade_across_a_cluster() -> None:
    """A session of paraphrases must not collapse to a single memory.

    Regression: comparing each candidate against every kept one let A~B and B~C
    chain into "keep A, drop B, drop C", which reduced an 8k store's recall from
    20 candidates to 4. One representative per redundancy cluster is the fix.
    """
    cfg = ForestConfig()
    from memory_system.candidate_graph import KIND_SEMANTIC

    # Five seeds all mutually near-identical, plus one distinct seed.
    nodes = [_node(f"s{i}", 0.9 - i * 0.01) for i in range(5)]
    nodes.append(_node("distinct", 0.5))
    edges = [
        GraphEdge(a=f"s{i}", b=f"s{j}", kind=KIND_SEMANTIC, weight=0.95)
        for i in range(5)
        for j in range(i + 1, 5)
    ]
    graph = _graph(nodes, edges)
    candidates = candidates_from_graph(graph, cfg=cfg)

    kept, dropped = suppress_redundant(candidates, graph, cfg=cfg)
    kept_ids = {c.id for c in kept}
    # Exactly one survivor from the clone cluster...
    assert len(kept_ids & {f"s{i}" for i in range(5)}) == 1, kept_ids
    # ...and the distinct seed is untouched.
    assert "distinct" in kept_ids
    assert len(dropped) == 4


def test_suppression_never_drops_an_expanded_node() -> None:
    """Expanded nodes were justified by a relation; redundancy must not prune them."""
    cfg = ForestConfig()
    from memory_system.candidate_graph import KIND_SEMANTIC

    nodes = [_node("seed", 0.9), _node("child", 0.0, hops=1)]
    edges = [GraphEdge(a="seed", b="child", kind=KIND_SEMANTIC, weight=0.95)]
    graph = _graph(nodes, edges)
    candidates = candidates_from_graph(graph, cfg=cfg)

    kept, dropped = suppress_redundant(candidates, graph, cfg=cfg)
    assert {c.id for c in kept} == {"seed", "child"}
    assert dropped == []


def test_suppression_is_deterministic_and_keeps_the_highest_utility() -> None:
    cfg = ForestConfig()
    from memory_system.candidate_graph import KIND_SEMANTIC

    nodes = [_node("lo", 0.4), _node("hi", 0.9)]
    edges = [GraphEdge(a="hi", b="lo", kind=KIND_SEMANTIC, weight=0.9)]
    graph = _graph(nodes, edges)
    candidates = candidates_from_graph(graph, cfg=cfg)
    kept, dropped = suppress_redundant(candidates, graph, cfg=cfg)
    assert [c.id for c in kept] == ["hi"]
    assert dropped == [("lo", "hi")]


def test_suppression_prefers_the_member_that_anchors_a_child() -> None:
    """A redundant seed carrying evidence outranks a slightly better-scoring twin.

    Regression. Within a redundancy cluster the members are near-duplicates by
    construction, so their utilities differ only slightly, but the cost of the
    choice is asymmetric: keeping the marginally better twin loses nothing (it
    says the same thing), while dropping the only member that anchors an expanded
    node strands that child -- it sits below κ with no edge to ride, so the
    solver can never select it. Measured: a 0.95 twin suppressed the 0.80 anchor
    and its linked context became unreachable.
    """
    from memory_system.candidate_graph import KIND_SEMANTIC

    cfg = ForestConfig()
    nodes = [_node("anchor", 0.5), _node("twin", 0.5), _node("child", 0.0, hops=1)]
    edges = [
        # Redundancy cluster: anchor and twin are duplicates.
        GraphEdge(a="anchor", b="twin", kind=KIND_SEMANTIC, weight=0.95),
        # Only ``anchor`` carries the child.
        GraphEdge(a="anchor", b="child", kind=KIND_SAME_SESSION, weight=0.9),
    ]
    graph = _graph(nodes, edges)
    # Force the twin to have the *higher* utility, so only the anchor rule can
    # save the anchor.
    candidates = [
        Candidate("anchor", 0.80),
        Candidate("twin", 0.95),
        Candidate("child", 0.11),
    ]
    kept, dropped = suppress_redundant(candidates, graph, cfg=cfg)
    kept_ids = {c.id for c in kept}
    assert "anchor" in kept_ids, "the member carrying a link to a child must survive"
    assert "twin" not in kept_ids
    assert "child" in kept_ids
    assert ("twin", "anchor") in dropped


def test_suppression_still_uses_utility_when_no_member_anchors_anything() -> None:
    """The anchor rule must not disable suppression or override utility blindly."""
    from memory_system.candidate_graph import KIND_SEMANTIC

    cfg = ForestConfig()
    nodes = [_node("a", 0.5), _node("b", 0.6)]
    edges = [GraphEdge(a="a", b="b", kind=KIND_SEMANTIC, weight=0.95)]
    graph = _graph(nodes, edges)
    kept, _ = suppress_redundant(
        [Candidate("a", 0.80), Candidate("b", 0.95)], graph, cfg=cfg
    )
    assert [c.id for c in kept] == ["b"]


# ── 2. role gating ─────────────────────────────────────────────────────


def test_near_duplicates_are_redundant_not_corroborating() -> None:
    """Two memories saying the same thing earn no structural credit."""
    cfg = ForestConfig()
    edge = GraphEdge(a="a", b="b", kind=KIND_SAME_SESSION, weight=0.9)
    role = role_for_edge(
        edge, anchor_similarity=0.95, node_similarity=0.93, node_hops=0, cfg=cfg
    )
    assert role == ROLE_REDUNDANT


def test_unrelated_pair_is_irrelevant() -> None:
    cfg = ForestConfig()
    edge = GraphEdge(a="a", b="b", kind=KIND_SEMANTIC, weight=0.4)
    role = role_for_edge(
        edge, anchor_similarity=0.9, node_similarity=0.05, node_hops=0, cfg=cfg
    )
    assert role == ROLE_IRRELEVANT


def test_same_session_moderately_similar_is_corroboration() -> None:
    cfg = ForestConfig()
    edge = GraphEdge(a="a", b="b", kind=KIND_SAME_SESSION, weight=0.9)
    role = role_for_edge(
        edge, anchor_similarity=0.8, node_similarity=0.55, node_hops=0, cfg=cfg
    )
    assert role == ROLE_CORROBORATION


def test_expanded_node_with_weak_anchor_is_irrelevant() -> None:
    """Nothing anchors it: admit nothing."""
    cfg = ForestConfig()
    edge = GraphEdge(a="a", b="b", kind=KIND_CONSECUTIVE, weight=0.5)
    role = role_for_edge(
        edge, anchor_similarity=cfg.delta - 0.1, node_similarity=0.0, node_hops=1, cfg=cfg
    )
    assert role == ROLE_IRRELEVANT


def test_role_for_kind_covers_every_kind_the_graph_emits() -> None:
    assert set(ROLE_FOR_KIND) == {KIND_SAME_SESSION, KIND_CONSECUTIVE, KIND_SEMANTIC}


# ── 3. reliability direction ───────────────────────────────────────────


def test_reliability_never_exceeds_its_ceiling() -> None:
    cfg = ForestConfig()
    for kind in (KIND_SAME_SESSION, KIND_CONSECUTIVE, KIND_SEMANTIC):
        w = edge_reliability(kind, 1.0, cfg=cfg)
        assert w <= getattr(cfg, {
            KIND_SAME_SESSION: "schema_ceiling_same_session",
            KIND_CONSECUTIVE: "schema_ceiling_consecutive",
            KIND_SEMANTIC: "schema_ceiling_semantic",
        }[kind]) + 1e-12


def test_reliability_falls_with_incremental_support() -> None:
    cfg = ForestConfig()
    ws = [edge_reliability(KIND_SAME_SESSION, inc, cfg=cfg) for inc in (0.1, 0.5, 1.0)]
    assert ws == sorted(ws)
    assert ws[0] < ws[-1]


def test_zero_incremental_yields_zero_reliability() -> None:
    cfg = ForestConfig()
    assert edge_reliability(KIND_SAME_SESSION, 0.0, cfg=cfg) == 0.0


def test_cost_is_negative_log_of_weight() -> None:
    v = VerifiedEdge(
        anchor_id="a", node_id="b", role=ROLE_CORROBORATION, incremental=1.0,
        weight=0.5, kind=KIND_SAME_SESSION,
    )
    assert v.cost == pytest.approx(-math.log(0.5))


def test_semantic_edge_novelty_uses_the_cosine_itself() -> None:
    """For a semantic edge, ``w`` is the cosine, so novelty is ``1−cos``."""
    cfg = ForestConfig()
    edge = GraphEdge(a="a", b="b", kind=KIND_SEMANTIC, weight=0.4)
    inc = incremental_support(
        edge, anchor_similarity=0.4, node_similarity=0.4,
        role=ROLE_CLARIFICATION, cfg=cfg,
    )
    assert inc == pytest.approx(0.6, abs=1e-6)


# ── 4. adoption condition: kappa cancels ───────────────────────────────


def test_adoption_condition_is_kappa_free() -> None:
    """``p_x − κ + B_e = p_x − λ·c_e``: the opening cost cancels exactly.

    Verified by algebra rather than by inspection, because the sign is easy to
    get backwards and the failure is silent either way.
    """
    for kappa in (0.12, 0.2, 5.0):
        p, w = 0.3, 0.6
        cfg = ForestConfig(kappa=kappa, lam=0.1)
        cost = -math.log(w)
        # Adopt marginal from Eq. 12, and the closed form it simplifies to.
        from_objective = (p - kappa) + (kappa - cfg.lam * cost)
        assert from_objective == pytest.approx(p - cfg.lam * cost)
        agree = from_objective > 0
        assert agree == can_adopt(p, w, cfg=cfg)


def test_adoption_rejects_an_edge_whose_uncertainty_outruns_the_node() -> None:
    cfg = ForestConfig()
    # w=0.45 -> c=0.799 -> lam*c=0.0799, just above the expanded-node p=0.0714.
    assert not can_adopt(0.0714, 0.45, cfg=cfg)
    # w=0.54 -> c=0.616 -> lam*c=0.0616, just below it.
    assert can_adopt(0.0714, 0.54, cfg=cfg)


def test_zero_weight_is_never_adoptable() -> None:
    cfg = ForestConfig()
    assert not can_adopt(1.0, 0.0, cfg=cfg)


# ── 5. end-to-end: the forest must degrade to top-K under large lam ─────


def test_large_lambda_collapses_forest_to_pointwise_topk() -> None:
    """With every relation unaffordable, selection == top-K by utility.

    ``k`` here is the *proposal* size, not the reader budget, so it is set to the
    pool size. That is deliberate: the paper's stage 1 is a fixed-cardinality
    1-swap search, and a swap that simultaneously drops one anchor and admits its
    child is not a 1-swap. Pinning this case at k=2 would be testing a limitation
    the paper documents rather than the behaviour under test (see the companion
    test below, which pins that limitation directly).
    """
    cfg = ForestConfig()
    nodes = [
        _node("s1", 0.9), _node("s2", 0.8),
        _node("x1", 0.0, hops=1), _node("x2", 0.0, hops=1),
    ]
    edges = [
        GraphEdge(a="s1", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
        GraphEdge(a="s2", b="x2", kind=KIND_SAME_SESSION, weight=0.9),
    ]
    graph = _graph(nodes, edges)

    verified = verify_edges(graph, cfg=cfg)
    assert len(verified) == 2, verified
    candidates = candidates_from_graph(graph, cfg=cfg)
    relations = relations_from_verified(verified)

    collapsed = select(candidates, relations, k=4, kappa=cfg.kappa, lam=1000.0)
    forested = select(candidates, relations, k=4, kappa=cfg.kappa, lam=cfg.lam)

    top4 = {c.id for c in sorted(candidates, key=lambda c: -c.utility)[:4]}
    # Both anchors plus both children are in the top-4 by utility, so the
    # discriminating signal is the *edges*: unaffordable ones contribute none.
    assert set(collapsed.nodes) == {"s1", "s2"}
    assert collapsed.edges == []
    assert set(forested.nodes) == top4
    assert set(forested.nodes) == {"s1", "s2", "x1", "x2"}
    assert forested.components == 2 and len(forested.edges) == 2


def test_swapping_an_anchor_for_its_child_is_not_a_one_swap() -> None:
    """Stage 1 cannot exchange an anchor for its own child in a single swap.

    This is a real limitation, not a bug to hide: at ``k=2`` the proposal is
    ``{s1, s2}`` and every 1-swap replaces one of them with a child, which throws
    away the anchor without keeping the edge -- so the optimum ``{s1,x1,s2,x2}``
    is unreachable there. Pinned so a future change to the solvers is a
    deliberate decision rather than an accident.
    """
    cfg = ForestConfig()
    nodes = [
        _node("s1", 0.9), _node("s2", 0.8),
        _node("x1", 0.0, hops=1), _node("x2", 0.0, hops=1),
    ]
    edges = [
        GraphEdge(a="s1", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
        GraphEdge(a="s2", b="x2", kind=KIND_SAME_SESSION, weight=0.9),
    ]
    graph = _graph(nodes, edges)
    candidates = candidates_from_graph(graph, cfg=cfg)
    relations = relations_from_verified(verify_edges(graph, cfg=cfg))

    tightened = select(candidates, relations, k=2, kappa=cfg.kappa, lam=cfg.lam)
    assert set(tightened.nodes) == {"s1", "s2"}
    assert tightened.edges == []


def test_verify_edges_keeps_only_the_best_anchor() -> None:
    """A node reachable from several anchors contributes exactly one edge."""
    cfg = ForestConfig()
    nodes = [_node("s1", 0.9), _node("s2", 0.6), _node("x1", 0.0, hops=1)]
    edges = [
        GraphEdge(a="s1", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
        GraphEdge(a="s2", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
    ]
    verified = verify_edges(_graph(nodes, edges), cfg=cfg)
    mine = [v for v in verified if v.node_id == "x1"]
    assert len(mine) == 1
    assert mine[0].anchor_id == "s1"  # higher-anchor-similarity wins


def test_verify_edges_drops_redundant_relations() -> None:
    cfg = ForestConfig()
    nodes = [_node("a", 0.9), _node("b", 0.95)]
    edges = [GraphEdge(a="a", b="b", kind=KIND_SAME_SESSION, weight=0.9)]
    assert verify_edges(_graph(nodes, edges), cfg=cfg) == []


def test_verify_edges_is_deterministic() -> None:
    cfg = ForestConfig()
    nodes = [_node("s1", 0.9), _node("s2", 0.6), _node("x1", 0.0, hops=1)]
    edges = [
        GraphEdge(a="s1", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
        GraphEdge(a="s2", b="x1", kind=KIND_SAME_SESSION, weight=0.9),
    ]
    first = [(v.anchor_id, v.node_id) for v in verify_edges(_graph(nodes, edges), cfg=cfg)]
    second = [(v.anchor_id, v.node_id) for v in verify_edges(_graph(nodes, edges), cfg=cfg)]
    assert first == second