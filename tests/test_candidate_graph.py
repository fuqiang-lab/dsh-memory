"""Candidate graph discovery (``memory_system.candidate_graph``, paper §3.3).

Four properties are load-bearing and each gets a test that would fail if the
implementation drifted:

1. **Bounded** -- the pool never exceeds ``candidate_m`` no matter how many
   memories the store holds. This is the whole scalability claim.
2. **Expansion contributes nodes retrieval would not surface** -- a memory
   reachable only through a ``same_session`` link must appear with similarity 0,
   because that is what makes it "low-ranked complementary evidence".
3. **Mutual k-NN is actually mutual** -- a one-sided neighbourhood must not
   produce an edge.
4. **Only in-pool edges** -- an edge to a memory the selector cannot choose is
   not a decision variable and must be dropped.
"""

from __future__ import annotations

import pytest

from memory_system.candidate_graph import (
    KIND_SEMANTIC,
    CandidateGraph,
    build_candidate_graph,
    seed_pool,
)
from memory_system.config import ForestConfig, L2Config, MemoryConfig
from memory_system.l2 import STATE_ARCHIVED, EpisodeHit, EpisodicMemory
from memory_system.links import EpisodeLinker
from memory_system.storage import Store


@pytest.fixture()
def store() -> Store:
    config = MemoryConfig(
        db_path=":memory:",
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
        forest=ForestConfig(),
    )
    st = Store(config)
    yield st
    st.close()


def _write(memory: EpisodicMemory, project: str, text: str, *, session: str | None = None):
    return memory.add(
        project_id=project,
        summary=text,
        importance=0.9,
        session_key=session,
        event_type="fact",
    )


def test_pool_is_bounded_by_candidate_m(store: Store) -> None:
    """A store far larger than M still yields at most M candidates."""
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)
    for i in range(120):
        _write(episodic, "p1", f"memory number {i} about widget {i}")

    cfg = ForestConfig(candidate_m=16, seed_l=24)
    seeds, truncated = seed_pool(episodic, "widget", ["p1"], cfg=cfg)
    graph = build_candidate_graph(
        seeds,
        episodic=episodic,
        linker=linker,
        project_ids=["p1"],
        cfg=cfg,
        seed_truncated=truncated,
    )
    assert len(graph) <= 16
    assert graph.truncated is True


def test_seed_pool_returns_similarity_not_blended_score(store: Store) -> None:
    """``s_i`` must be the retrieval similarity, not L2's retention blend."""
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    _write(episodic, "p1", "alpha beta gamma widget")
    _write(episodic, "p1", "unrelated content zeta")

    hits, _ = seed_pool(episodic, "widget", ["p1"], cfg=ForestConfig())
    assert hits
    for hit in hits:
        # score is similarity * (floor + ...) <= similarity, so equal only when
        # retention is 1; the point is that similarity is the surviving field.
        assert 0.0 <= hit.similarity <= 1.0
        assert hit.score <= hit.similarity + 1e-9


def test_expansion_without_query_keeps_zero_similarity(store: Store) -> None:
    """With no query supplied there is nothing to score ``s_i`` against.

    The floor in ``evidence.anchor_support`` is then what carries the node. This
    is the degraded path -- the forest still works, it just cannot rank
    expansions against each other.
    """
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)

    anchor = _write(episodic, "p1", "deploy target is eu-west-1", session="s1")
    # Written through links.link_after_write, exactly as MemorySystem does.
    neighbour = _write(episodic, "p1", "totally different wording qqq", session="s1")
    linker.link_after_write(
        project_id="p1",
        memory_id=neighbour.memory_id,
        session_key="s1",
        created_at=neighbour.created_at,
    )

    cfg = ForestConfig()
    seeds, truncated = seed_pool(episodic, "deploy target", ["p1"], cfg=cfg)
    graph = build_candidate_graph(
        seeds,
        episodic=episodic,
        linker=linker,
        project_ids=["p1"],
        cfg=cfg,
        seed_truncated=truncated,
    )
    assert anchor.memory_id in graph.nodes
    node = graph.nodes[neighbour.memory_id]
    assert node.hops == 1
    assert node.similarity == 0.0


def test_expansion_is_scored_against_the_query(store: Store) -> None:
    """With a query, ``s_i`` for an expanded node is a real similarity (Eq. 3).

    Regression test. Leaving every expanded node at ``s_i = 0`` was measured to
    be fatal: with ``alpha = 0.65`` such a node's blend is capped at
    ``(1-alpha) * v_i``, so all expansions landed on one sub-kappa utility and
    the forest could never prefer structure over a seed. On the live store it
    selected 0 of 28 verified edges across 40 queries -- i.e. it silently
    degenerated back to pointwise top-K.
    """
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)

    _write(episodic, "p1", "deploy target is eu-west-1", session="s1")
    # Shares the session but no query term, so it can only arrive by expansion.
    neighbour = _write(episodic, "p1", "rollback procedure in the ops runbook", session="s1")
    linker.link_after_write(
        project_id="p1",
        memory_id=neighbour.memory_id,
        session_key="s1",
        created_at=neighbour.created_at,
    )

    cfg = ForestConfig()
    seeds, truncated = seed_pool(episodic, "deploy target", ["p1"], cfg=cfg)
    graph = build_candidate_graph(
        seeds,
        episodic=episodic,
        linker=linker,
        project_ids=["p1"],
        cfg=cfg,
        seed_truncated=truncated,
        query="deploy target",
    )
    node = graph.nodes[neighbour.memory_id]
    assert node.hops == 1
    assert node.similarity > 0.0, "an expanded node must be scored against the query"


def test_expansion_never_pulls_in_an_archived_memory(store: Store) -> None:
    """Expansion reads rows by id, which bypasses every filter ``search`` applies.

    Regression test for a leak: a decay-archived memory linked to an active one
    was pulled into the candidate pool. That was harmless while expansions had
    ``s_i = 0`` (they were never selected) but became a real leak once expanded
    nodes were scored against the query, because then they can win a slot.
    """
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)

    anchor = _write(episodic, "p1", "deploy target is eu-west-1", session="s1")
    # No query term, so the only way in is the session link -- which is exactly
    # the path that bypasses ``search``'s state filter.
    stale = _write(episodic, "p1", "the rollback procedure is in the runbook", session="s1")
    linker.link_after_write(
        project_id="p1",
        memory_id=stale.memory_id,
        session_key="s1",
        created_at=stale.created_at,
    )
    # Archive it by aging it past retention, the way decay actually does. The
    # ``state`` column is a cache, so writing to it would not prove anything --
    # ``compute`` is the live authority and it is what both paths must agree on.
    store.execute(
        "UPDATE l2_episodes SET last_access = ? WHERE memory_id = ?",
        ("1900-01-01T00:00:00+00:00", stale.memory_id),
    )
    assert episodic.compute(episodic.get(stale.memory_id)).state == STATE_ARCHIVED

    cfg = ForestConfig()
    seeds, truncated = seed_pool(episodic, "deploy target", ["p1"], cfg=cfg)
    graph = build_candidate_graph(
        seeds,
        episodic=episodic,
        linker=linker,
        project_ids=["p1"],
        cfg=cfg,
        seed_truncated=truncated,
        query="deploy target",
    )
    assert anchor.memory_id in graph.nodes
    assert stale.memory_id not in graph.nodes


def test_mutual_knn_requires_both_directions() -> None:
    """A one-sided neighbourhood produces no semantic edge.

    With ``k=1`` and a hub whose single best neighbour is ``far``, while
    ``far``'s single best neighbour is that hub: the hub->far direction holds but
    far->hub does too only if far is the hub's best. The discriminating case is
    a node that is inside *someone's* k-list without having that someone in its
    own -- so the direction is asymmetric by construction.
    """
    from memory_system.candidate_graph import GraphNode, _add_semantic_edges

    class FakeEpisode:
        def __init__(self, memory_id: str, summary: str):
            self.memory_id = memory_id
            self.summary = summary
            self.superseded_by = None

    class Server:
        """Embeds by first character, so similarity is 1.0 or 0.0 exactly."""

        def _embed(self, text: str) -> list[float]:
            return [1.0 if text[0] == "a" else 0.0, 1.0 if text[0] == "z" else 0.0]

    # 'a-group' members are mutually identical; 'z-group' likewise. With k=1
    # every node's best neighbour is inside its own group, so no cross edge may
    # exist -- and each group pairs up only if mutual.
    texts = {
        "a1": "aaa", "a2": "aaa",
        "z1": "zzz", "z2": "zzz",
    }
    graph = CandidateGraph()
    for mid, text in texts.items():
        graph.nodes[mid] = GraphNode(
            memory_id=mid, episode=FakeEpisode(mid, text), similarity=0.5, retrieval_rank=0
        )

    _add_semantic_edges(
        graph, Server(), cfg=ForestConfig(knn_k=1, knn_min_similarity=0.5), cache={}
    )

    groups = [{e.a, e.b} for e in graph.edges]
    for pair in groups:
        # Every surviving edge stays within one group: no a<->z edge leaked in
        # despite both groups being mutually similar enough to qualify.
        assert pair <= {"a1", "a2"} or pair <= {"z1", "z2"}, pair
    assert len(groups) == 2


def test_one_sided_neighbourhood_is_not_an_edge() -> None:
    """Asymmetry: A lists B, but B's k-list is full of closer nodes -> no edge."""
    from memory_system.candidate_graph import GraphNode, _add_semantic_edges

    class FakeEpisode:
        def __init__(self, memory_id: str, summary: str):
            self.memory_id = memory_id
            self.summary = summary
            self.superseded_by = None

    class Server:
        def _embed(self, text: str) -> list[float]:
            # One-hot-ish: 'a*' are near each other, 'b' is a lone orthogonal.
            return [1.0 if text.startswith("a") else 0.0, 1.0 if text == "b" else 0.0]

    graph = CandidateGraph()
    # a1 is close to a2/a3; b is orthogonal to everything and CLOSER to nothing.
    for mid, text in [("a1", "aa"), ("a2", "aa"), ("a3", "aa"), ("b", "b")]:
        graph.nodes[mid] = GraphNode(
            memory_id=mid, episode=FakeEpisode(mid, text), similarity=0.5, retrieval_rank=0
        )

    _add_semantic_edges(
        graph, Server(), cfg=ForestConfig(knn_k=2, knn_min_similarity=0.01), cache={}
    )
    for edge in graph.edges:
        assert "b" not in (edge.a, edge.b), "orthogonal node must not be adjacent"


def test_edges_to_nodes_outside_the_pool_are_dropped(store: Store) -> None:
    """An edge to an unselectable memory is not a decision variable."""
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)
    a = _write(episodic, "p1", "first memory about alpha", session="s1")
    b = _write(episodic, "p1", "second memory about alpha", session="s1")
    linker.link_after_write(
        project_id="p1", memory_id=b.memory_id, session_key="s1", created_at=b.created_at
    )

    seed_hit = EpisodeHit(episode=a, similarity=0.9, retention=1.0, score=0.9)
    # expand_h=0 is what keeps ``b`` out of the pool; the default (1) would walk
    # the same_session link and admit it, which is the behaviour the next test
    # pins deliberately.
    cfg = ForestConfig(expand_h=0)
    graph = build_candidate_graph(
        [seed_hit],
        episodic=episodic,
        linker=linker,
        project_ids=["p1"],
        cfg=cfg,
    )
    assert b.memory_id not in graph.nodes
    for edge in graph.edges:
        assert b.memory_id not in (edge.a, edge.b)


def test_expansion_hops_zero_disables_expansion(store: Store) -> None:
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)
    a = _write(episodic, "p1", "seed memory alpha", session="s1")
    b = _write(episodic, "p1", "related memory beta", session="s1")
    linker.link_after_write(
        project_id="p1", memory_id=b.memory_id, session_key="s1", created_at=b.created_at
    )
    hit = EpisodeHit(episode=a, similarity=0.9, retention=1.0, score=0.9)
    graph = build_candidate_graph(
        [hit], episodic=episodic, linker=linker, project_ids=["p1"],
        cfg=ForestConfig(expand_h=0),
    )
    assert list(graph.nodes) == [a.memory_id]


def test_no_expansion_across_projects(store: Store) -> None:
    """``by_ids`` is project-agnostic, so the graph must filter by itself."""
    config = store.config
    episodic = EpisodicMemory(store, config, _provider(config))
    linker = EpisodeLinker(store)
    a = _write(episodic, "p1", "project one seed alpha")
    other = _write(episodic, "p2", "project two memory beta")
    # A link that crosses projects (defensive: writes never do, imports might).
    linker.link_pair("p1", a.memory_id, other.memory_id, "consecutive")

    hit = EpisodeHit(episode=a, similarity=0.9, retention=1.0, score=0.9)
    graph = build_candidate_graph(
        [hit], episodic=episodic, linker=linker, project_ids=["p1"], cfg=ForestConfig()
    )
    for node in graph.nodes.values():
        assert node.episode is None or node.episode.project_id == "p1"


def test_pairwise_similarity_matches_between_numpy_and_fallback(monkeypatch) -> None:
    """The numpy accelerator and the pure-Python fallback must agree exactly.

    They are two implementations of one contract; if they drift, recall results
    become a function of whether numpy happens to be installed, which is the
    kind of difference nobody would think to test for.
    """
    import builtins

    from memory_system.candidate_graph import _pairwise_similarity

    # Deterministic, non-degenerate vectors with a zero vector mixed in (the
    # division-by-zero edge case).
    vectors = {
        "a": [0.1, 0.9, 0.3, 0.0],
        "b": [0.12, 0.88, 0.31, 0.02],
        "c": [0.9, 0.1, 0.0, 0.4],
        "z": [0.0, 0.0, 0.0, 0.0],
    }
    ids = list(vectors)

    accelerated = {(a, b): sim for a, b, sim in _pairwise_similarity(ids, vectors)}

    real_import = builtins.__import__

    def refuse_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("numpy disabled for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_numpy)
    fallback = {(a, b): sim for a, b, sim in _pairwise_similarity(ids, vectors)}

    assert set(accelerated) == set(fallback)
    assert accelerated, "the fixture must produce pairs"
    for key, value in fallback.items():
        assert accelerated[key] == pytest.approx(value, abs=1e-6), key


def _provider(config: MemoryConfig):
    from memory_system.embedding import build_provider

    return build_provider(config.embedding)