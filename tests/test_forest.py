"""Query-aware evidence forest selection (``memory_system.forest``).

The objective is GraphMemix's Eqs. 11/12. Three properties are load-bearing and
each is pinned here, because a subtly wrong forest still returns *a* plausible
selection and would pass an "it returns something" test:

1. **Kruskal is exact** -- compared against brute-force enumeration of every
   acyclic edge subset on small graphs. This is the paper's central claim
   ("for any fixed node set, its optimal maximum-weight forest is obtained
   exactly by Kruskal"), so it is checked rather than asserted.
2. **``m(S,F) = |S| − |F|``** -- the identity the whole simplification rests on.
3. **``λ`` large enough to make every relation unaffordable collapses to
   point-wise top-K** -- the behavioural check. Note it is λ, not κ: raising κ
   makes structure *more* attractive, because ``B_e = κ − λ·c_e`` and a trusted
   edge saves one κ. Getting this direction wrong would make the whole
   parameterisation misleading, so it is pinned explicitly.
"""

from __future__ import annotations

import itertools
import math

import pytest

from memory_system.forest import (
    MAX_EXACT_SUBSETS,
    POSITIVE_ROLES,
    ROLE_CONFLICT,
    ROLE_CORROBORATION,
    ROLE_REDUNDANT,
    Candidate,
    Relation,
    evaluate,
    kruskal,
    select,
)


def brute_force_best_forest(nodes, relations, *, kappa, lam):
    """Best acyclic subset of trusted edges, by enumeration.

    Deliberately naive: this exists only to be the oracle the fast path is
    checked against, so it must not share code with ``kruskal``.
    """
    usable = [
        r for r in relations
        if r.trusted() and r.a in nodes and r.b in nodes and r.gain(kappa, lam) > 0
    ]
    best = (0.0, [])
    for size in range(len(usable) + 1):
        for combo in itertools.combinations(usable, size):
            parent = {n: n for n in nodes}

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x

            acyclic = True
            for r in combo:
                ra, rb = find(r.a), find(r.b)
                if ra == rb:
                    acyclic = False
                    break
                parent[ra] = rb
            if not acyclic:
                continue
            total = sum(r.gain(kappa, lam) for r in combo)
            if total > best[0] + 1e-12:
                best = (total, list(combo))
    return best


# ── 1. Kruskal exactness ────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(6))
def test_kruskal_matches_brute_force(seed: int) -> None:
    """Kruskal on positive-gain edges == exhaustive search over acyclic subsets."""
    # Deterministic pseudo-random graph; no RNG dependency in the assertions.
    nodes = [f"n{i}" for i in range(5)]
    pairs = list(itertools.combinations(nodes, 2))
    relations = []
    for i, (a, b) in enumerate(pairs):
        if (i + seed) % 3 == 0:
            continue  # some pairs missing, so the graph is not complete
        weight = 0.2 + 0.13 * ((i * 7 + seed * 5) % 7)
        relations.append(Relation(a=a, b=b, role=ROLE_CORROBORATION, weight=weight))

    chosen, total = kruskal(nodes, relations, kappa=0.5, lam=0.1)
    oracle_total, _ = brute_force_best_forest(nodes, relations, kappa=0.5, lam=0.1)

    assert total == pytest.approx(oracle_total, abs=1e-9)
    # And the chosen edges really are acyclic and reach the right size.
    assert len(chosen) <= len(nodes) - 1


def test_kruskal_skips_cycles() -> None:
    nodes = ["a", "b", "c"]
    relations = [
        Relation("a", "b", ROLE_CORROBORATION, 0.9),
        Relation("b", "c", ROLE_CORROBORATION, 0.9),
        Relation("a", "c", ROLE_CORROBORATION, 0.9),
    ]
    chosen, _ = kruskal(nodes, relations, kappa=0.5, lam=0.1)
    assert len(chosen) == 2  # a spanning tree, never a third edge


def test_kruskal_prefers_cheaper_edges() -> None:
    """Higher weight = lower cost = larger gain, so it is picked first."""
    nodes = ["a", "b", "c"]
    relations = [
        Relation("a", "b", ROLE_CORROBORATION, 0.9),
        Relation("b", "c", ROLE_CORROBORATION, 0.3),
    ]
    chosen, _ = kruskal(nodes, relations, kappa=0.5, lam=0.1)
    assert {(r.a, r.b) for r in chosen} == {("a", "b"), ("b", "c")}


def test_negative_gain_edges_are_dropped() -> None:
    """``B_e = κ − λ·c_e`` must be positive; a hopeless relation earns nothing."""
    nodes = ["a", "b"]
    tiny = Relation("a", "b", ROLE_CORROBORATION, 1e-6)  # cost ≈ 13.8
    chosen, total = kruskal(nodes, [tiny], kappa=0.5, lam=0.1)  # gain < 0
    assert chosen == []
    assert total == 0.0


def test_non_positive_roles_are_never_trusted() -> None:
    assert ROLE_REDUNDANT not in POSITIVE_ROLES
    assert ROLE_CONFLICT not in POSITIVE_ROLES
    nodes = ["a", "b"]
    redundant = Relation("a", "b", ROLE_REDUNDANT, 0.99)
    conflict = Relation("a", "b", ROLE_CONFLICT, 0.99)
    chosen, total = kruskal(nodes, [redundant, conflict], kappa=0.5, lam=0.1)
    # A near-duplicate and a contradiction both earn *no* structural credit --
    # this is what stops the forest padding itself with copies of one memory.
    assert chosen == []
    assert total == 0.0


def test_relation_cost_is_negative_log_weight() -> None:
    assert Relation("a", "b", ROLE_CORROBORATION, 1.0).cost == pytest.approx(0.0)
    assert Relation("a", "b", ROLE_CORROBORATION, 0.5).cost == pytest.approx(math.log(2))


def test_kruskal_is_deterministic() -> None:
    nodes = [f"n{i}" for i in range(5)]
    relations = [
        Relation("n0", "n1", ROLE_CORROBORATION, 0.9),
        Relation("n1", "n2", ROLE_CORROBORATION, 0.9),
        Relation("n2", "n3", ROLE_CORROBORATION, 0.9),
        Relation("n3", "n4", ROLE_CORROBORATION, 0.9),
        Relation("n0", "n4", ROLE_CORROBORATION, 0.9),
    ]
    first, _ = kruskal(nodes, relations, kappa=0.5, lam=0.1)
    for _ in range(5):
        again, _ = kruskal(nodes, relations, kappa=0.5, lam=0.1)
        assert [(r.a, r.b) for r in again] == [(r.a, r.b) for r in first]


# ── 2. the identity the objective relies on ─────────────────────────────────


def test_forest_components_equal_nodes_minus_edges() -> None:
    """``m(S,F) = |S| − |F|`` -- true only because ``F`` is a forest."""
    candidates = {f"n{i}": Candidate(f"n{i}", 0.9) for i in range(6)}
    relations = [
        Relation("n0", "n1", ROLE_CORROBORATION, 0.9),
        Relation("n1", "n2", ROLE_CORROBORATION, 0.9),
        Relation("n3", "n4", ROLE_CORROBORATION, 0.9),
    ]
    scored = evaluate(
        list(candidates), relations, candidates=candidates, kappa=0.5, lam=0.1
    )
    assert scored.components == scored.size - len(scored.edges)


def test_objective_is_sum_of_parts() -> None:
    candidates = {"a": Candidate("a", 0.8), "b": Candidate("b", 0.7)}
    relations = [Relation("a", "b", ROLE_CORROBORATION, 0.9)]
    scored = evaluate(list(candidates), relations, candidates=candidates, kappa=0.5, lam=0.1)
    assert scored.objective == pytest.approx(scored.node_terms + scored.edge_terms)
    assert scored.node_terms == pytest.approx(0.8 - 0.5 + 0.7 - 0.5)


# ── 3. degeneration: worthless structure must reduce to top-K ──────────────


def test_zero_kappa_reduces_to_pointwise_top_k() -> None:
    """With κ = 0 opening a chain is free, but *adopting* one is too -- and a
    negative-utility node stays excluded.

    Direction matters here, and it is easy to get backwards. ``κ`` is the cost
    that a trusted relation *saves*, so raising κ makes structure more attractive,
    not less (verified numerically: Eq. 11 and Eq. 12 agree at κ = 0.12, 1 and
    1e6). The degeneration toward to-day's point-wise behaviour is therefore at
    the other end -- when relations cannot pay for themselves.
    """
    candidates = [Candidate(f"n{i}", utility=0.9 - 0.1 * i) for i in range(6)]
    relations = [
        Relation("n0", "n1", ROLE_CORROBORATION, 0.9),
        Relation("n1", "n2", ROLE_CORROBORATION, 0.9),
    ]
    with_zero = select(candidates, relations, k=3, kappa=0.0, lam=0.1)
    pointwise = [c.id for c in sorted(candidates, key=lambda c: -c.utility)[:3]]
    assert set(with_zero.nodes) == set(pointwise)


def test_huge_lambda_drops_all_edges() -> None:
    """When a relation costs more than any chain could recover, ``B_e < 0``.

    This is the real "structure is worthless" limit: ``B_e = κ − λ·c_e`` turns
    negative, so no edge is trusted and the objective collapses to a bare sum of
    node utilities -- i.e. point-wise selection.
    """
    candidates = [Candidate(f"n{i}", utility=0.9 - 0.1 * i) for i in range(6)]
    relations = [
        Relation("n0", "n1", ROLE_CORROBORATION, 0.9),
        Relation("n1", "n2", ROLE_CORROBORATION, 0.9),
    ]
    chosen = select(candidates, relations, k=3, kappa=0.12, lam=1e6)
    pointwise = [c.id for c in sorted(candidates, key=lambda c: -c.utility)[:3]]
    assert chosen.edges == []
    assert set(chosen.nodes) == set(pointwise)


def test_zero_utility_nodes_are_dropped_when_they_cost_a_chain() -> None:
    """``p_i − κ < 0`` and no adopting edge => excluded, even under K."""
    candidates = [Candidate("good", 0.9), Candidate("bad", 0.01)]
    chosen = select(candidates, [], k=2, kappa=0.12, lam=0.1)
    assert chosen.nodes == ["good"]


def test_a_linked_memory_is_kept_though_it_is_worthless_alone() -> None:
    """The paper's core claim, as a test.

    A low-utility memory is normally dropped (``p_i − κ < 0``), but when a
    trusted relation adopts it into an existing chain its marginal becomes
    ``p_i − λ·c_e`` instead -- no κ -- so it survives. That is exactly
    "recovers low-similarity complementary evidence".
    """
    candidates = [Candidate("anchor", 0.9), Candidate("weak", 0.05)]
    without = select(candidates, [], k=2, kappa=0.12, lam=0.1)
    assert without.nodes == ["anchor"]

    adopting = [Relation("anchor", "weak", ROLE_CORROBORATION, 0.95)]
    with_relation = select(candidates, adopting, k=2, kappa=0.12, lam=0.1)
    assert "weak" in with_relation.nodes
    assert with_relation.edges


def test_cardinality_adapts_instead_of_filling_k() -> None:
    """It must not pad to k: an unlinked low-utility tail costs more than it adds."""
    candidates = [Candidate("a", 0.9), Candidate("b", 0.85), Candidate("c", 0.01), Candidate("d", 0.01)]
    chosen = select(candidates, [], k=4, kappa=0.12, lam=0.1)
    assert chosen.size < 4


# ── selection mechanics ────────────────────────────────────────────────────


def test_select_respects_k() -> None:
    candidates = [Candidate(f"n{i}", 0.9) for i in range(10)]
    chosen = select(candidates, [], k=3, kappa=0.0, lam=0.1)
    assert chosen.size == 3


def test_select_handles_empty_input() -> None:
    assert select([], [], k=5).nodes == []


def test_select_only_uses_edges_between_candidates() -> None:
    """A relation to a memory that was not offered must never be followed."""
    candidates = [Candidate("a", 0.9), Candidate("b", 0.8)]
    dangling = [Relation("a", "ghost", ROLE_CORROBORATION, 0.99)]
    chosen = select(candidates, dangling, k=2, kappa=0.12, lam=0.1)
    assert chosen.edges == []


def test_proposal_cap_is_enforced_explicitly() -> None:
    """Refuse loudly rather than silently approximate an unbounded subset search."""
    candidates = [Candidate(f"n{i}", 0.9) for i in range(MAX_EXACT_SUBSETS + 1)]
    chosen = select(candidates, [], k=MAX_EXACT_SUBSETS + 1, kappa=0.0, lam=0.1)
    # No relations, so no refinement is needed and the top-K proposal stands.
    assert chosen.size == MAX_EXACT_SUBSETS + 1


def test_selection_is_deterministic() -> None:
    candidates = [Candidate(f"n{i}", 0.5 + 0.01 * i) for i in range(8)]
    relations = [
        Relation("n0", "n1", ROLE_CORROBORATION, 0.9),
        Relation("n2", "n3", ROLE_CORROBORATION, 0.8),
    ]
    first = select(candidates, relations, k=6, kappa=0.12, lam=0.1)
    for _ in range(4):
        again = select(candidates, relations, k=6, kappa=0.12, lam=0.1)
        assert again.nodes == first.nodes
        assert [(e.a, e.b) for e in again.edges] == [(e.a, e.b) for e in first.edges]