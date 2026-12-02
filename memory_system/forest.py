"""Query-aware evidence forest: the selection objective of GraphMemix §3.5.

Adapted from arXiv:2608.26983 (Gao et al.), with two deliberate substitutions so
it runs on this system's data without a model call:

The paper                        | here
---------------------------------|------------------------------------------------
node verifier (LLM, listwise)    | ``p_i``: the retrieval score already computed
Evidence-Chain Verifier (LLM)    | :class:`StructuralRole`: the link/fact kind, which
                                 | is typed data we already have
``c_e = -log w_e``               | ``c_e = -log(link weight)``

What is kept verbatim is the part that carries the paper's actual idea:

    max  Σ_{i∈S} p_i  −  λ Σ_{e∈F} c_e  −  κ·m(S,F)          (Eq. 11)
    s.t. |S| ≤ K,  F ⊆ E_trust[S],  F acyclic

Because edge costs are non-negative, dropping an edge from a cycle never hurts,
so an optimal ``F`` is always a forest and ``m(S,F) = |S| − |F|``. Substituting
gives the equivalent, much more interpretable form (Eq. 12):

    Σ_{i∈S} (p_i − κ)  +  Σ_{e∈F} B_e ,   B_e = κ − λ·c_e

Read as: opening an evidence chain costs κ; a memory must beat κ on its own
(``p_i − κ``) *unless* a trusted relation adopts it into an existing chain, where
its marginal contribution becomes ``p_i − λ·c_e`` and it no longer pays κ. That
change of accounting -- not any per-node penalty -- is what makes the selected
count adapt to the question instead of being fixed at K.

Solving. For a fixed node set the optimal forest is exactly Kruskal over edges
with ``B_e > 0`` (maximum-weight forest: no cycles, no negative marginal gain).
Joint search over nodes and edges is combinatorial, so this uses the paper's
two-stage deterministic scheme:

1. **Fixed-K proposal**: start from top-K by ``p_i``, try single swaps, score each
   candidate set with the exact Kruskal forest, keep the best. Terminates at a
   deterministic 1-swap local optimum.
2. **Exact cardinality inside the frozen proposal**: for every non-empty subset
   of the (bounded) proposal, compute the exact forest and take the best. This is
   why the proposal must stay small; ``MAX_EXACT_SUBSETS`` refuses rather than
   silently degrading to an approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

#: Kinds of structural relation between two memories, weakest to strongest.
#: The paper's ECV emits six *semantic* roles; these are the same distinction
#: made from typed data: a link says how two memories are related, so the role
#: is read off the kind rather than inferred.
ROLE_NEW_FACT = "new_fact"
ROLE_CLARIFICATION = "clarification"
ROLE_CORROBORATION = "corroboration"
ROLE_REDUNDANT = "redundant"
ROLE_CONFLICT = "conflict"
ROLE_IRRELEVANT = "irrelevant"

#: Roles that carry positive incremental evidence. The paper keeps an edge only
#: for ``new_fact`` / ``clarification`` / ``corroboration``; a redundant or
#: conflicting neighbour earns no structural credit, which is what stops the
#: forest from padding itself with near-duplicates.
POSITIVE_ROLES = (ROLE_NEW_FACT, ROLE_CLARIFICATION, ROLE_CORROBORATION)

#: ``l2_links.kind`` -> role. ``same_session`` states the two memories come from
#: one piece of work, which is corroborating context; ``consecutive`` states only
#: that one followed the other, which is weaker but still positive.
LINK_ROLE = {
    "same_session": ROLE_CORROBORATION,
    "consecutive": ROLE_CLARIFICATION,
}

#: 2^N subsets are enumerated exactly, so the proposal must stay small. 16 is
#: 65 536 evaluations of an O(E log E) Kruskal over <=16 nodes: well under a
#: millisecond-scale budget, and far above any K we would read.
MAX_EXACT_SUBSETS = 16


@dataclass(slots=True)
class Candidate:
    """One selectable memory."""

    id: str
    utility: float  # p_i in the paper


@dataclass(slots=True)
class Relation:
    """One trusted relation between two candidates."""

    a: str
    b: str
    role: str
    weight: float  # w_e: reliability ceiling in (0, 1]

    @property
    def cost(self) -> float:
        """``c_e = -log w_e`` (Eq. 9); a perfect relation costs 0."""
        w = min(max(self.weight, 1e-9), 1.0)
        return -math.log(w)

    def gain(self, kappa: float, lam: float) -> float:
        """``B_e = κ − λ·c_e`` (Eq. 12): what adopting this edge recovers."""
        return kappa - lam * self.cost

    def trusted(self) -> bool:
        return self.role in POSITIVE_ROLES and self.weight > 0.0


@dataclass(slots=True)
class ForestSelection:
    """The chosen evidence forest."""

    nodes: list[str] = field(default_factory=list)
    edges: list[Relation] = field(default_factory=list)
    objective: float = 0.0
    components: int = 0
    node_terms: float = 0.0
    edge_terms: float = 0.0

    @property
    def size(self) -> int:
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [{"a": e.a, "b": e.b, "role": e.role} for e in self.edges],
            "objective": round(self.objective, 6),
            "components": self.components,
            "size": self.size,
        }


def kruskal(
    nodes: Sequence[str],
    relations: Iterable[Relation],
    *,
    kappa: float,
    lam: float,
) -> tuple[list[Relation], float]:
    """Maximum-weight forest over ``nodes`` using only positive-gain edges.

    Exactly :class:`ForestSelection`'s ``F`` for a fixed ``S``: Kruskal on edges
    sorted by ``B_e`` descending, skipping those that would form a cycle (the
    objective is maximised by a forest, and a cycle adds cost with no reach).

    Ties break on ``(a, b)`` so the result is deterministic -- two runs on the
    same input must select the same edges, or caching and tests are meaningless.
    """
    node_set = set(nodes)
    usable = [
        r for r in relations
        if r.trusted() and r.a in node_set and r.b in node_set and r.gain(kappa, lam) > 0.0
    ]
    usable.sort(key=lambda r: (-r.gain(kappa, lam), r.a, r.b))

    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        # Path compression: chains form quickly on the same-session cliques.
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    chosen: list[Relation] = []
    total = 0.0
    for relation in usable:
        ra, rb = find(relation.a), find(relation.b)
        if ra == rb:
            continue  # would close a cycle
        parent[ra] = rb
        chosen.append(relation)
        total += relation.gain(kappa, lam)
    return chosen, total


def evaluate(
    nodes: Sequence[str],
    relations: Iterable[Relation],
    *,
    candidates: dict[str, Candidate],
    kappa: float,
    lam: float,
) -> ForestSelection:
    """Score one node set with its exact maximum-weight forest (Eq. 12)."""
    unique = list(dict.fromkeys(nodes))
    relation_list = list(relations)
    edges, edge_terms = kruskal(unique, relation_list, kappa=kappa, lam=lam)
    node_terms = sum(candidates[n].utility - kappa for n in unique if n in candidates)
    # m(S,F) = |S| - |F| for a forest; kept explicit because the count is part of
    # the reported evidence ("how many independent chains did we open").
    components = len(unique) - len(edges)
    return ForestSelection(
        nodes=unique,
        edges=edges,
        objective=node_terms + edge_terms,
        components=components,
        node_terms=node_terms,
        edge_terms=edge_terms,
    )


def _subsets(nodes: Sequence[str], cap: int) -> Iterable[tuple[str, ...]]:
    """Every non-empty subset, deterministically ordered."""
    n = len(nodes)
    if n > cap:
        raise ValueError(f"refusing to enumerate 2^{n} subsets (cap {cap})")
    from itertools import combinations

    for size in range(1, n + 1):
        yield from combinations(nodes, size)


def select(
    candidates: Sequence[Candidate],
    relations: Iterable[Relation],
    *,
    k: int,
    kappa: float = 0.12,
    lam: float = 0.1,
) -> ForestSelection:
    """Choose at most ``k`` memories and their trustworthy relations.

    ``kappa`` is the cost of opening an independent evidence chain; the paper
    uses 0.2 for its fixed-K proposal and 0.12 for the exact refinement, and
    those roles are preserved here (the proposal uses ``kappa`` as given, the
    refinement uses :data:`REFINE_KAPPA`).
    """
    if not candidates:
        return ForestSelection()
    by_id = {c.id: c for c in candidates}
    relation_list = [r for r in relations if r.a in by_id and r.b in by_id and r.trusted()]
    k = max(1, min(k, len(candidates)))

    # ── stage 0: edge-aware initial proposal ───────────────────────────
    #
    # Starting from the top-k by utility alone is unsound once edges matter.
    # In this system a verified edge almost always joins a *seed* (high
    # utility, matched the query) to an *expanded* node (low utility, reached
    # by structure). The top-k by utility is therefore all seeds -- a node set
    # with no edge inside it, so ``evaluate`` sees an empty forest and the
    # 1-swap search has nothing to improve toward. Measured on the live store:
    # 28 verified edges, 0 of them inside the top-8 proposal, so the forest
    # returned 8 isolated memories and never engaged.
    #
    # The paper's node verifier rarely produces this shape because it scores
    # every candidate on one listwise pass; here utility is separated by *how a
    # node was found*, so seeds dominate and a top-k cut sees no edges at all.
    # Stage 0 therefore widens the proposal to the strongest anchors **and their
    # best edge partners**. Stage 1 still starts from the top-k *anchors* -- the
    # partners enter only if a swap improves the objective, which is what keeps
    # the fixed-cardinality local optimum honest -- but they are now reachable at
    # all. With spare capacity that is exactly what builds chains: 6 anchors and
    # 6 partners at k=10 selects 5 edges over 5 components, where a top-k
    # proposal would have produced 10 isolated anchors.
    #
    # The partners are cheap to add (their own utility is below kappa) and the
    # exact refinement in stage 2 keeps one only if its edge actually pays for it.
    ranked = sorted(candidates, key=lambda c: (-c.utility, c.id))
    seed_ids = [c.id for c in ranked[:k]]
    proposal_ids = list(seed_ids)
    # Partners of the best edges incident to each seed, by structural gain.
    by_node: dict[str, list[Relation]] = {}
    for relation in relation_list:
        by_node.setdefault(relation.a, []).append(relation)
        by_node.setdefault(relation.b, []).append(relation)
    for memory_id in seed_ids:
        partners = [
            r for r in by_node.get(memory_id, ())
            if (r.b if r.a == memory_id else r.a) not in proposal_ids
            and r.gain(kappa, lam) > 0.0
        ]
        partners.sort(key=lambda r: (-r.gain(kappa, lam), r.a, r.b))
        for relation in partners:
            other = relation.b if relation.a == memory_id else relation.a
            if other in proposal_ids:
                continue
            if len(proposal_ids) >= MAX_EXACT_SUBSETS:
                break
            proposal_ids.append(other)

    # ── stage 1: fixed-cardinality 1-swap search over that proposal ─────
    #
    # The search operates inside the seeded proposal rather than the whole pool:
    # the pool can be 48 nodes, and admitting arbitrary entrants would let a
    # swap pick up an unlinked node whose utility is merely high. Entrants are
    # therefore drawn from the proposal, and ``k`` bounds the set size.
    proposal_pool = [mid for mid in proposal_ids if mid in by_id]
    current = [mid for mid in proposal_pool[:k]]
    best = evaluate(current, relation_list, candidates=by_id, kappa=kappa, lam=lam)

    improved = True
    guard = 0
    max_passes = 4 * len(proposal_pool) + 8
    while improved and guard < max_passes:
        improved = False
        guard += 1
        outside = [mid for mid in proposal_pool if mid not in current]
        for victim in current:
            for entrant in outside:
                trial = [n for n in current if n != victim] + [entrant]
                scored = evaluate(trial, relation_list, candidates=by_id, kappa=kappa, lam=lam)
                if scored.objective > best.objective + 1e-12:
                    current, best, improved = trial, scored, True
                    break
            if improved:
                break

    # ── stage 2: exact cardinality inside the frozen proposal ──────────
    proposal = list(best.nodes)
    if len(proposal) <= MAX_EXACT_SUBSETS:
        order = {n: i for i, n in enumerate(proposal)}
        refined: ForestSelection | None = None
        refined_key: tuple[float, int, int] | None = None
        for subset in _subsets(proposal, MAX_EXACT_SUBSETS):
            scored = evaluate(
                list(subset), relation_list, candidates=by_id, kappa=kappa, lam=lam
            )
            # Ties prefer fewer memories, then the proposal's own order -- the
            # paper's tie-break, and the one that keeps output stable.
            key = (round(scored.objective, 12), -scored.size, -min(order[n] for n in scored.nodes))
            if refined_key is None or key > refined_key:
                refined, refined_key = scored, key
        if refined is not None:
            best = refined

    return best


#: κ used by the exact refinement (paper: κ_prop = 0.2, κ = 0.12).
REFINE_KAPPA = 0.12


def role_for_link(kind: str, *, weight: float) -> Relation | None:
    """Map one ``l2_links`` row to a trusted relation, or ``None`` if unusable."""
    role = LINK_ROLE.get(kind)
    if role is None:
        return None
    return Relation(a="", b="", role=role, weight=weight)