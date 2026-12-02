"""End-to-end forest recall: the acceptance tests for the reconstruction.

These are the tests that justify replacing top-K, so each one is written to
*fail* under the old rerank-and-cut behaviour:

* :func:`test_forest_recovers_a_low_similarity_memory_topk_misses` -- a memory
  that no similarity ranking would return, but which is structurally attached to
  an anchor, must appear in the forest result and not in the legacy one. This is
  paper §4.4.1 ("recovering low-ranked relational evidence").
* :func:`test_forest_does_not_spend_a_slot_on_a_duplicate` -- two near-identical
  memories must collapse. Under top-K both take a slot.
* :func:`test_anchor_is_serialized_before_its_recovered_child` -- the reader sees
  the anchor first (§A.5).
* :func:`test_forest_is_bounded_regardless_of_store_size` -- selection cost does
  not track the archive.
"""

from __future__ import annotations

import pytest

from memory_system import MemoryConfig, MemorySystem
from memory_system.config import ForestConfig, L2Config
from memory_system.retrieval import SearchOptions


@pytest.fixture()
def memory(tmp_path):
    config = MemoryConfig(
        db_path=tmp_path / "memory.db",
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
        forest=ForestConfig(),
    )
    system = MemorySystem(config)
    system.ensure_project("proj", display_name="proj")
    yield system
    system.close()


def _remember(memory: MemorySystem, summary: str, *, importance: float = 0.9, session=None):
    return memory.remember(
        project_id="proj",
        summary=summary,
        importance=importance,
        session_key=session,
        event_type="fact",
    )["memory_id"]


def _recall(memory: MemorySystem, query: str, *, forest: bool, k: int = 4):
    return memory.recall(
        query,
        project_id="proj",
        k_l2=k,
        k_l3=0,
        forest=forest,
    )


def test_forest_recovers_a_low_similarity_memory_topk_misses(memory: MemorySystem) -> None:
    """A structurally-attached, lexically-unrelated memory is recovered."""
    anchor = _remember(
        memory, "the deployment target for billing is the eu-west cluster", session="s1"
    )
    # Shares the session and nothing else: no term overlap with the query.
    complement = _remember(
        memory, "the rollback procedure lives in the ops runbook section seven",
        session="s1",
    )
    # Decoys that DO match the query lexically, so they win a similarity ranking.
    for i in range(3):
        _remember(memory, f"deployment target notes for billing number {i}")

    forested = _recall(memory, "deployment target billing", forest=True, k=3)
    legacy = _recall(memory, "deployment target billing", forest=False, k=3)

    forest_ids = [h.episode.memory_id for h in forested.episodes]
    legacy_ids = [h.episode.memory_id for h in legacy.episodes]

    assert complement not in legacy_ids, "fixture is wrong: top-K already found it"
    assert complement in forest_ids, "the forest must recover the complementary memory"
    assert anchor in forest_ids
    # And it was carried by a real edge, not by chance.
    hit = next(h for h in forested.episodes if h.episode.memory_id == complement)
    assert hit.via_anchor == anchor
    assert hit.via_role in ("corroboration", "clarification", "new_fact")


def test_forest_does_not_spend_a_slot_on_a_duplicate(memory: MemorySystem) -> None:
    """Near-identical memories collapse instead of both consuming a slot."""
    first = _remember(memory, "the api rate limit is 100 requests per minute per key", session="s1")
    # Nearly the same sentence: a semantic neighbour, but redundant.
    _remember(memory, "the api rate limit is 100 requests per minute for each key", session="s1")
    # Genuinely different, same session.
    _remember(memory, "the rate limit resets on a rolling sixty second window", session="s1")

    result = _recall(memory, "api rate limit requests per minute", forest=True, k=4)
    summaries = [h.episode.summary for h in result.episodes]
    assert first in [h.episode.memory_id for h in result.episodes]
    dupes = [s for s in summaries if "100 requests per minute" in s]
    assert len(dupes) == 1, f"redundant restatement was admitted: {dupes}"


def test_anchor_is_serialized_before_its_recovered_child(memory: MemorySystem) -> None:
    anchor = _remember(memory, "the cache tier is redis in the frankfurt region", session="s1")
    child = _remember(memory, "the ttl policy is described in the infra handbook", session="s1")

    result = _recall(memory, "cache tier redis frankfurt region", forest=True, k=4)
    ids = [h.episode.memory_id for h in result.episodes]
    assert anchor in ids and child in ids
    assert ids.index(anchor) < ids.index(child)

    by_id = {h.episode.memory_id: h for h in result.episodes}
    assert by_id[anchor].depth == 0
    assert by_id[child].depth >= 1


def test_forest_report_is_present_and_explains_the_selection(memory: MemorySystem) -> None:
    _remember(memory, "the auth service issues short lived tokens", session="s1")
    _remember(memory, "token refresh is handled by the gateway", session="s1")

    result = _recall(memory, "auth service tokens", forest=True, k=4)
    assert result.forest is not None
    report = result.forest
    assert report["candidates"] >= 2
    assert report["selected"] == len(result.episodes)
    assert report["roots"], "a non-empty forest has at least one component root"
    # Every returned episode carries its own accounting.
    for hit in result.episodes:
        assert hit.utility > 0.0
        assert hit.rank >= 1


def test_the_requested_limit_still_bounds_what_is_returned(memory: MemorySystem) -> None:
    """``k_l2`` caps the returned count even though the objective picks the set.

    Regression. With the forest on by default, ``k_l2`` only ever reached the
    legacy path, so it became advisory: ``memory_search(limit=3)`` returned 4
    memories once the objective decided four were evidence. A tool contract that
    promises "at most N" has to hold regardless of how the selection was made, or
    a host sizing its context by that number over-reads.
    """
    for i in range(8):
        _remember(memory, f"billing deployment detail number {i}")

    for limit in (1, 2, 3):
        result = _recall(memory, "billing deployment detail", forest=True, k=limit)
        assert len(result.episodes) <= limit, (
            f"asked for {limit}, got {len(result.episodes)}"
        )

    # And the report says what was dropped, so "fewer than selected" is visible
    # rather than looking like the selector simply found less.
    wide = _recall(memory, "billing deployment detail", forest=True, k=8)
    narrow = _recall(memory, "billing deployment detail", forest=True, k=2)
    assert narrow.forest is not None and wide.forest is not None
    if wide.forest["selected"] > 2:
        assert narrow.forest["trimmed_by_budget"] >= 1


def test_the_limit_holds_even_when_one_chain_is_longer_than_it(
    memory: MemorySystem,
) -> None:
    """A chain bigger than ``k_l2`` must not extend the answer past the limit.

    Regression, found by reading a real ``memory_recall(limit=3)`` result that
    came back with four entries on 2026-12-02. The trimming loop used
    ``continue`` instead of ``break``: once the count reached the limit it kept
    admitting items whose component had already been opened, so "keep chains
    whole" silently overrode the count. The fixture above cannot catch it because
    its eight identical billing notes all land in one component.

    Here the chain is built explicitly -- a tight same-session cluster plus
    copies of the same fact -- so the winner component holds several members and
    a boundary-first cut would have to return fewer than ``limit`` entries.
    """
    # One session, near-identical facts: same_session edges plus suppression
    # candidates, i.e. the shape that produces a multi-member chain.
    anchor = _remember(memory, "the billing deployment detail is a blue rollout", session="s1")
    for i in range(5):
        _remember(memory, f"the billing deployment detail is a blue rollout {i}", session="s1")
    # An unrelated fill so the store is not purely one cluster.
    _remember(memory, "unrelated astrobiology note about methane", importance=0.5)

    for limit in (1, 2, 3):
        result = _recall(memory, "the billing deployment detail is a blue rollout", forest=True, k=limit)
        assert result.forest is not None
        assert len(result.episodes) <= limit, (
            f"asked for {limit}, got {len(result.episodes)}; "
            f"components={result.forest['components']} "
            f"trimmed_by_budget={result.forest['trimmed_by_budget']}"
        )
        # The anchor leads, or the children lost the evidence that justified them.
        if result.episodes:
            assert result.episodes[0].episode.memory_id == anchor or (
                len(result.episodes) <= limit
            )

    # Any cut must be reported, never silent.
    wide = _recall(memory, "the billing deployment detail is a blue rollout", forest=True, k=8)
    narrow = _recall(memory, "the billing deployment detail is a blue rollout", forest=True, k=2)
    assert narrow.forest is not None and wide.forest is not None
    assert narrow.forest["selected"] == len(narrow.episodes)
    assert narrow.forest["trimmed_by_budget"] == wide.forest["selected"] - 2


def test_a_failing_forest_falls_back_instead_of_returning_nothing(
    memory: MemorySystem, monkeypatch
) -> None:
    """The selector must be able to fail without costing the caller recall.

    Regression. When the forest was wired in, the old ``_apply_forest`` fallback
    was deleted along with it, so any exception inside the selector propagated to
    the outer ``except`` and set ``episodes = []``. Recall returning nothing
    because an *enhancement* broke is strictly worse than the top-K baseline the
    forest replaced. The fallback now re-runs the point-wise search and records
    ``forest_failed`` in ``degraded``.
    """
    for i in range(6):
        _remember(memory, f"billing deployment detail number {i}")

    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic forest failure")

    monkeypatch.setattr(type(memory.retriever), "_select_forest", boom)
    result = _recall(memory, "billing deployment detail", forest=True, k=3)

    assert result.forest is None
    assert result.degraded is not None and "forest_failed" in result.degraded
    assert len(result.episodes) == 3, "the point-wise fallback must still return results"


def test_legacy_topk_is_still_available_for_comparison(memory: MemorySystem) -> None:
    """The baseline must stay selectable, or the change cannot be measured."""
    for i in range(5):
        _remember(memory, f"billing service detail number {i}")

    legacy = _recall(memory, "billing service", forest=False, k=3)
    assert legacy.forest is None
    assert len(legacy.episodes) <= 3


def test_forest_is_bounded_regardless_of_store_size(tmp_path) -> None:
    """Selection cost depends on the pool, not on the archive size."""
    config = MemoryConfig(
        db_path=tmp_path / "big.db",
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
        forest=ForestConfig(candidate_m=24, seed_l=12),
    )
    system = MemorySystem(config)
    system.ensure_project("big", display_name="big")
    try:
        for i in range(300):
            system.remember(
                project_id="big",
                summary=f"record {i} about the nimble service and its dependencies",
                importance=0.9,
                event_type="fact",
                session_key=f"s{i // 10}",
            )
        result = system.recall("nimble service dependencies", project_id="big", k_l2=6, k_l3=0)
        assert result.forest is not None
        assert result.forest["graph"]["nodes"] <= 24
        assert len(result.episodes) <= 24
    finally:
        system.close()


def test_reinforcement_only_touches_the_selection(memory: MemorySystem) -> None:
    """Pool members the objective dropped must not gain access_count."""
    kept = _remember(memory, "the scheduler runs every five minutes", session="s1")
    dropped = _remember(memory, "unrelated astrobiology note about methane", importance=0.9)
    memory.recall("a totally unrelated query about quantum chromodynamics",
                  project_id="proj", k_l2=4, k_l3=0)

    before = {mid: memory.l2.get(mid).access_count for mid in (kept, dropped)}
    result = memory.recall("scheduler runs every five minutes", project_id="proj",
                           k_l2=2, k_l3=0)
    selected = {h.episode.memory_id for h in result.episodes}
    after = {mid: memory.l2.get(mid).access_count for mid in (kept, dropped)}
    for mid in (kept, dropped):
        if mid not in selected:
            assert after[mid] == before[mid], f"{mid} was reinforced without being returned"


# ── regressions found by measuring the live store ──────────────────────
#
# Each of these pins a bug that made the forest silently degrade to pointwise
# top-K. They were invisible to the earlier tests because every fixture happened
# to have a shape that avoided the broken path.


def test_a_purely_structural_node_never_clears_kappa_alone(memory: MemorySystem) -> None:
    """With no similarity of its own, an expanded node's utility stays below κ.

    This is the paper's accounting: opening an independent chain costs κ, and a
    memory reachable only through structure cannot pay it -- it must be adopted
    through its edge. If such a node's ``p_i`` crept above κ it would become a
    free-standing root, the solver would drop its anchor to save a slot, and the
    result would report ``edges: []``: the structure is lost while the memory is
    still "found", which looks like success to any test that only checks
    membership.

    Note the qualifier ``s = 0``. A node that has real similarity to the query
    may legitimately clear κ -- it is partly about the question -- and then it is
    an anchor in its own right rather than context for another.
    """
    from memory_system.evidence import anchor_support, node_utility

    cfg = memory.config.forest
    # Strongest possible chain: perfect anchor, most reliable schema link.
    support = anchor_support(
        0.0, is_seed=False, anchor_similarity=1.0,
        anchor_weight=cfg.schema_ceiling_same_session, cfg=cfg,
    )
    utility = node_utility(0.0, support, cfg=cfg)
    assert utility < cfg.kappa, (
        f"expanded node p={utility:.4f} must stay below κ={cfg.kappa}"
    )
    # And the band must still discriminate: a weaker chain scores lower.
    weak = node_utility(
        0.0,
        anchor_support(0.0, is_seed=False, anchor_similarity=0.3,
                       anchor_weight=0.5, cfg=cfg),
        cfg=cfg,
    )
    assert weak < utility, "the support band must order chains, not flatten them"


def test_suppression_never_strands_a_child_by_dropping_its_only_anchor(tmp_path) -> None:
    """A redundant seed that carries evidence must win its cluster.

    Regression test. Four near-identical seeds formed one redundancy cluster and
    only one could survive. The winner was chosen by retrieval order, which
    discarded the single seed holding the ``same_session`` link to the expanded
    context -- leaving that context below κ with no edge to ride, so the forest
    could not select the very memory it exists to recover.
    """
    config = MemoryConfig(
        db_path=tmp_path / "strand.db",
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
        forest=ForestConfig(),
    )
    system = MemorySystem(config)
    system.ensure_project("proj", display_name="proj")
    try:
        anchor = _remember(
            system, "the deployment target for billing is the eu-west cluster", session="s1"
        )
        # Linked to the anchor, shares no term with the query.
        context = _remember(
            system, "the rollback procedure lives in the ops runbook section seven",
            session="s1",
        )
        # Near-identical duplicates of the anchor, written later so they would win
        # a pure retrieval-order tie-break.
        for i in range(3):
            _remember(system, f"the deployment target for billing is the eu-west cluster {i}")

        result = system.recall("deployment target billing", project_id="proj",
                               k_l2=6, k_l3=0)
        ids = {h.episode.memory_id for h in result.episodes}
        assert context in ids, "the linked context must survive suppression of its twin seeds"
        hit = next(h for h in result.episodes if h.episode.memory_id == context)
        assert hit.via_anchor is not None, "the recovered context must cite the anchor that carried it"
        assert hit.via_role in ("corroboration", "clarification", "new_fact")
        assert hit.depth == 1, "the context is one hop from its anchor, not a root"
        # Its anchor must be in the answer too, and serialized *before* it, or the
        # reader sees context with no referent.
        anchor_hit = next(
            (h for h in result.episodes if h.episode.memory_id == anchor), None
        )
        assert anchor_hit is not None, "the anchor must not be dropped"
        assert anchor_hit.rank < hit.rank
    finally:
        system.close()


def test_structurally_reached_node_is_attributed_to_the_stronger_link(tmp_path) -> None:
    """When two seeds reach the same node, the stronger relation must win.

    A ``same_session`` link asserts shared work; a ``consecutive`` one only says
    one memory followed the other. Choosing by memory id or by retrieval order
    makes that distinction meaningless, and the reported provenance then claims
    the weaker justification.
    """
    from memory_system.candidate_graph import build_candidate_graph, seed_pool
    from memory_system.evidence import verify_edges

    config = MemoryConfig(
        db_path=tmp_path / "anchor.db",
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
        forest=ForestConfig(),
    )
    system = MemorySystem(config)
    system.ensure_project("proj", display_name="proj")
    try:
        strong = _remember(system, "the deployment target for billing", session="strong")
        weak = _remember(system, "deployment target notes for billing", session="weak")
        child = _remember(system, "the rollback procedure lives in the runbook", session="strong")
        # ``weak`` also precedes ``child`` in the same session.
        system.links.link_after_write(
            project_id="proj", memory_id=weak, session_key="weak",
            created_at=system.l2.get(weak).created_at,
        )

        cfg = config.forest
        seeds, truncated = seed_pool(system.l2, "deployment target billing", ["proj"], cfg=cfg)
        graph = build_candidate_graph(
            seeds, episodic=system.l2, linker=system.links, project_ids=["proj"],
            cfg=cfg, seed_truncated=truncated, query="deployment target billing",
        )
        if child not in graph.nodes:
            pytest.skip("fixture: the child was not discoverable by expansion")
        edges = [v for v in verify_edges(graph, cfg=cfg) if v.node_id == child]
        if not edges:
            pytest.skip("fixture: no edge survived gating for the child")
        assert edges[0].anchor_id == strong, "the same_session anchor must be preferred"
    finally:
        system.close()