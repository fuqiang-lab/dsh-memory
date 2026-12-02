"""L3 retrieval: routing, the fact fast path, and RRF fusion.

The deep path (Personalized PageRank, community summaries, iterative rewrites)
was removed: no real call ever reached it, and the live graph is too sparse
(``avg_degree ~1``) for multi-hop expansion to help. These tests cover what
remains — L2 recall, the L3 fact fast path, fusion and the budgets around them.
"""

from __future__ import annotations

import json

import pytest

from memory_system import FactInput, MemorySystem, SearchOptions
from memory_system.retrieval import rrf_fuse, route_query


def build_graph(memory: MemorySystem, project: str) -> None:
    edges = [
        ("billing-service", "depends_on", "payment-gateway"),
        ("billing-service", "uses", "postgres"),
        ("payment-gateway", "depends_on", "bank-api"),
        ("bank-api", "depends_on", "tls-certificate"),
        ("billing-service", "located_in", "eu-west-1"),
        ("billing-service", "owns", "invoice-worker"),
        ("invoice-worker", "uses", "postgres"),
    ]
    for head, relation, tail in edges:
        memory.l3.add_fact(project, FactInput(head=head, relation=relation, tail=tail, confidence=0.8))


def edge_names(result) -> set[str]:
    return {f"{f.head.name} {f.edge.relation} {f.tail.name}" for f in result.facts}


# ── routing ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "query,kind,reason",
    [
        ("billing-service", "point", None),
        ("billing 和 payment 之间是什么关系", "relational", "relational_marker"),
        ("总结一下做过哪些工作", "global", "global_marker"),
        ("以前 billing 用的是什么", "temporal", "temporal_hint"),
    ],
)
def test_router_classifies_the_query(query: str, kind: str, reason: str | None):
    """Routing is recorded for observability; it no longer selects a path.

    A plain point query carries no reason: nothing matched, which is the honest
    answer rather than a label invented to fill the field.
    """
    plan = route_query(query)
    assert plan.kind == kind
    if reason is None:
        assert plan.reasons == []
    else:
        assert reason in plan.reasons


def test_route_plan_has_no_deep_flag():
    """``use_deep`` is gone: a leftover caller would be silently misled."""
    plan = route_query("billing 和 payment 的关系")
    assert not hasattr(plan, "use_deep")
    assert not hasattr(plan, "explicit")


def test_result_has_no_community_or_rewrite_fields(memory: MemorySystem, project: str):
    build_graph(memory, project)
    result = memory.recall("billing-service", project_id=project)
    payload = result.to_dict()
    assert "communities" not in payload
    assert "rewrites" not in payload
    assert "deep" not in payload["route"]


# ── fast path ───────────────────────────────────────────────────────────


def test_fast_path_returns_incident_facts(memory: MemorySystem, project: str):
    build_graph(memory, project)
    result = memory.recall("billing-service", project_id=project, mode="fast")
    names = edge_names(result)
    assert "billing-service uses postgres" in names
    assert "billing-service owns invoice-worker" in names


def test_fact_lookup_works_with_no_matching_episode(memory: MemorySystem, project: str):
    """L3's real job: a query matching no episode still gets its facts."""
    build_graph(memory, project)
    result = memory.recall("payment-gateway depends_on bank-api", project_id=project)
    assert not result.episodes
    assert result.facts


def test_fast_path_does_not_cross_projects(memory: MemorySystem, project: str):
    build_graph(memory, project)
    memory.ensure_project("proj-b")
    memory.l3.add_fact("proj-b", FactInput(head="billing-service", relation="uses", tail="mysql"))
    result = memory.recall("billing-service postgres mysql", project_id=project, mode="fast")
    tails = {f.tail.name for f in result.facts}
    assert "postgres" in tails
    assert "mysql" not in tails


def test_fast_path_scans_the_edge_table_once(memory: MemorySystem, project: str):
    """One answer must not read the whole graph twice.

    The fast path needs every entity (names for the rendered fact) and every
    current edge (adjacency), and it used to get the entities by calling
    ``load_subgraph`` -- which also selects the full edge table -- only to
    discard the edge list it paid for. With the adjacency build that was two
    complete ``l3_edges`` scans per cold search.
    """
    build_graph(memory, project)
    edge_reads: list[str] = []

    original = memory.store.query

    def counting(sql, params=()):
        if "FROM l3_edges" in sql:
            edge_reads.append(sql)
        return original(sql, params)

    memory.store.query = counting
    try:
        result = memory.recall("billing-service", project_id=project, mode="fast")
    finally:
        del memory.store.query  # restore the class method
    assert result.facts, "fixture graph should answer this query"
    assert len(edge_reads) == 1


# ── fusion ──────────────────────────────────────────────────────────────


def test_rrf_fusion_prefers_agreement():
    class Item:
        def __init__(self, key):
            self.key = key
            self.score = 1.0

    a = [Item("x"), Item("y")]
    b = [Item("y"), Item("z")]
    fused = rrf_fuse([a, b], key=lambda i: i.key)
    assert fused[0].key == "y"


def test_token_budget_trims_results(memory: MemorySystem, project: str):
    for i in range(40):
        memory.l3.add_fact(project, FactInput(head="hub", relation="related_to", tail=f"leaf-{i}-x"))
    result = memory.retriever.search(
        "hub", SearchOptions(project_ids=[project], k_l3=30, token_budget=40)
    )
    assert result.tokens_estimated <= 40
    # Budget trimming is normal operation, so it is reported on its own field:
    # ``degraded`` stays reserved for actual failures (a broken search path).
    assert result.trimmed
    assert result.degraded is None


def test_empty_query_returns_empty(memory: MemorySystem, project: str):
    result = memory.recall("   ", project_id=project)
    assert result.empty


def test_recall_includes_episodes(memory: MemorySystem, project: str):
    memory.l2.add(project_id=project, summary="billing service retries failed charges three times", importance=0.8)
    result = memory.recall("billing service retries", project_id=project)
    assert result.episodes
    assert "retries" in result.episodes[0].episode.summary


# ── evidence and forgetting ─────────────────────────────────────────────


def test_forgotten_episode_stops_serving_its_facts(memory: MemorySystem, project: str):
    """Forget must retire the L3 edges whose only source it archived.

    L2 filters ``meta.forgotten_at`` on its own; the graph reads the edge table
    directly, so without this every fact justified by the forgotten episode
    would keep surfacing in recall.
    """
    from memory_system.summary import MemoryNotepad

    remembered = memory.remember(
        project_id=project,
        summary="billing-service 迁移到 eu-west-1 区域",
        event_type="decision",
        facts=[{"head": "billing-service", "relation": "located_in", "tail": "eu-west-1"}],
    )
    memory_id = remembered["memory_id"]
    assert "billing-service located_in eu-west-1" in edge_names(
        memory.recall("billing-service", project_id=project)
    )

    notepad = MemoryNotepad(memory)
    notepad.forget(memory_id)
    hidden = memory.recall("billing-service", project_id=project)
    assert memory_id not in [h.episode.memory_id for h in hidden.episodes]
    assert "billing-service located_in eu-west-1" not in edge_names(hidden)

    notepad.restore(memory_id)
    restored = memory.recall("billing-service", project_id=project)
    assert "billing-service located_in eu-west-1" in edge_names(restored)


def test_fact_with_one_live_source_outlives_a_forgotten_one(memory: MemorySystem, project: str):
    """A fact still supported by a visible episode must not be hidden."""
    from memory_system.summary import MemoryNotepad

    first = memory.remember(
        project_id=project,
        summary="billing-service 部署在 postgres 之上",
        facts=[{"head": "billing-service", "relation": "uses", "tail": "postgres"}],
    )
    second = memory.remember(
        project_id=project,
        summary="billing-service 再次确认使用 postgres 数据库",
        facts=[{"head": "billing-service", "relation": "uses", "tail": "postgres"}],
    )
    edge = memory.store.query_one(
        "SELECT edge_id, meta FROM l3_edges WHERE relation = 'uses' AND valid_to IS NULL"
    )
    assert edge is not None
    sources = json.loads(edge["meta"])["episode_ids"]
    assert set(sources) == {first["memory_id"], second["memory_id"]}

    MemoryNotepad(memory).forget(first["memory_id"])
    result = memory.recall("billing-service postgres", project_id=project, mode="fast")
    assert "billing-service uses postgres" in edge_names(result)


# ── adjacency cache ─────────────────────────────────────────────────────


def test_adjacency_cache_invalidates_on_edge_updates(memory: MemorySystem, project: str):
    """The adjacency stamp must see UPDATE-shaped graph mutations.

    Row count does not move on strengthen (confidence/meta UPDATE), dispute
    (meta UPDATE) or close (valid_to UPDATE) — a count-based stamp kept
    serving stale edges for all three.
    """
    build_graph(memory, project)
    memory.retriever._adjacency([project])  # prime the cache

    row = memory.store.query_one(
        "SELECT edge_id, head_id FROM l3_edges "
        "WHERE relation = 'uses' AND head_id = "
        "(SELECT entity_id FROM l3_entities WHERE name = 'billing-service') "
        "AND valid_to IS NULL"
    )
    edge_id, head_id = row["edge_id"], row["head_id"]

    def cached_edge():
        adj = memory.retriever._adjacency([project])
        return next(e for e in adj[head_id] if e.edge_id == edge_id)

    # ── strengthen: same claim with new supporting evidence ──
    episode = memory.remember(project_id=project, summary="postgres is the datastore")
    before = cached_edge().confidence
    memory.l3.add_fact(
        project,
        FactInput(head="billing-service", relation="uses", tail="postgres",
                  confidence=0.8, episode_ids=[episode["memory_id"]]),
    )
    assert cached_edge().confidence > before

    # ── dispute: pure meta UPDATE ──
    memory.store.execute(
        "UPDATE l3_edges SET meta = json_set(meta, '$.disputed', 1) WHERE edge_id = ?",
        (edge_id,),
    )
    assert cached_edge().disputed is True

    # ── close: the row leaves the current set entirely ──
    memory.l3.close_edge(edge_id)
    adj = memory.retriever._adjacency([project])
    assert edge_id not in [e.edge_id for e in adj[head_id]]

    # ── another project with identical aggregates must not alias ──
    memory.ensure_project("proj-b")
    memory.l3.add_fact("proj-b", FactInput(head="alpha", relation="uses", tail="beta", confidence=0.8))
    other = memory.retriever._adjacency(["proj-b"])
    assert all(e.project_id == "proj-b" for edges in other.values() for e in edges)
    assert len(other) == 2


def test_adjacency_cache_notices_an_equal_length_meta_rewrite(memory: MemorySystem, project: str):
    """Disputing an edge must invalidate the adjacency cache even when the
    serialized `meta` keeps its exact character length.

    The stamp used `length(meta)` as its only view of meta content, so a
    same-length rewrite was invisible and a stale adjacency (still containing
    a now-disputed edge) was served for the rest of the process lifetime.
    `l3.py` writes the flag with `json_set`, which is exactly this shape: the
    value goes 0 -> 1 while the length is unchanged.
    """
    decision = memory.l3.add_fact(
        project, FactInput(head="billing-service", relation="depends_on", tail="postgres")
    )
    assert decision.status == "accepted"
    edge_id = decision.edge.edge_id

    with memory.store.transaction():
        memory.store.execute(
            "UPDATE l3_edges SET meta = json_set(meta, '$.disputed', 0) WHERE edge_id = ?",
            (edge_id,),
        )
    before_meta = memory.store.query_one(
        "SELECT meta FROM l3_edges WHERE edge_id = ?", (edge_id,)
    )["meta"]
    # Warm the cache so a missed invalidation would actually be served.
    memory.retriever._adjacency([project])
    stamp_before = memory.retriever._adjacency_cache[0]

    with memory.store.transaction():
        memory.store.execute(
            "UPDATE l3_edges SET meta = json_set(meta, '$.disputed', 1) WHERE edge_id = ?",
            (edge_id,),
        )
    after_meta = memory.store.query_one(
        "SELECT meta FROM l3_edges WHERE edge_id = ?", (edge_id,)
    )["meta"]
    assert len(before_meta) == len(after_meta), "the rewrite must be length-preserving to be meaningful"

    memory.retriever._adjacency([project])
    stamp_after = memory.retriever._adjacency_cache[0]
    assert stamp_after != stamp_before


# ── temporal belief state ───────────────────────────────────────────────


def test_as_of_recall_answers_the_belief_state_at_that_time(memory: MemorySystem, project: str):
    """``as_of`` must select the validity window, not be dropped: recall at T
    shows the edges whose interval covers T — earlier beliefs stay visible
    after they were superseded by intuition of "current", closed/retracted
    rows are hidden after their ``valid_to``, future-dated facts do not leak
    back in."""
    early = memory.l3.add_fact(
        project,
        FactInput(head="gateway", relation="depends_on", tail="bank-api"),
        recorded_at="2026-01-01T00:00:00+00:00",
    )
    assert early.status != "rejected"
    memory.l3.close_edge(early.edge.edge_id, valid_to="2026-03-01T00:00:00+00:00")
    late = memory.l3.add_fact(
        project,
        FactInput(head="gateway", relation="depends_on", tail="bank-api-eu"),
        recorded_at="2026-04-01T00:00:00+00:00",
    )
    assert late.status != "rejected"

    between = memory.recall("gateway depends_on", project_id=project, as_of="2026-02-01T00:00:00+00:00")
    tails = {h.tail.name for h in between.facts}
    assert "bank-api" in tails
    assert "bank-api-eu" not in tails  # valid_from is 2026-04-01: not believed yet

    after = memory.recall("gateway depends_on", project_id=project, as_of="2026-05-01T00:00:00+00:00")
    tails = {h.tail.name for h in after.facts}
    assert "bank-api-eu" in tails
    assert "bank-api" not in tails  # closed at 2026-03-01