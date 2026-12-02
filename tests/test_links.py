"""Structural memory-to-memory links (``l2_links``).

The links layer exists because facts alone left the store structureless: a
memory entered the graph only when the model supplied a fact triple, which left
86.2% of a 1210-memory store with no edge at all. These tests pin the three
properties that make the layer safe to run on a real store:

* deterministic -- derived from ``session_key`` and write order, never from
  summary text, so a link cannot assert something the store did not record;
* idempotent -- one row per unordered pair, re-running writes nothing;
* additive -- the backfill never mutates an episode or a fact.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from memory_system import MemoryConfig, MemorySystem
from memory_system.links import (
    MAX_SESSION_GROUP,
    KIND_CONSECUTIVE,
    KIND_SAME_SESSION,
    EpisodeLinker,
    _ordered,
)


@pytest.fixture()
def memory() -> MemorySystem:
    home = Path(tempfile.mkdtemp()) / "mem"
    system = MemorySystem(MemoryConfig.for_home(home))
    system.ensure_project("p1")
    try:
        yield system
    finally:
        system.close()


def write(memory: MemorySystem, summary: str, *, session: str | None = None, project: str = "p1") -> str:
    return memory.remember(
        project_id=project, summary=summary, session_key=session
    )["memory_id"]


# ── write path ──────────────────────────────────────────────────────────────


def test_first_write_has_no_neighbour(memory: MemorySystem) -> None:
    """A brand-new project has nothing to link to; zero links is correct."""
    memory.remember(project_id="p1", summary="第一条记忆")
    assert memory.store.scalar("SELECT count(*) FROM l2_links") == 0


def test_consecutive_write_links_to_previous(memory: MemorySystem) -> None:
    first = write(memory, "第一条记忆，关于 billing-service")
    second = write(memory, "第二条记忆，关于 billing-service 的重试")

    kinds = {link.kind for link in memory.links.links_of(second)}
    assert KIND_CONSECUTIVE in kinds
    neighbours = {link.src_id for link in memory.links.links_of(second)} | {
        link.dst_id for link in memory.links.links_of(second)
    }
    assert first in neighbours


def test_same_session_links_all_members(memory: MemorySystem) -> None:
    ids = [write(memory, f"会话内的第 {i} 条", session="s1") for i in range(3)]

    for memory_id in ids:
        kinds = {link.kind for link in memory.links.links_of(memory_id)}
        assert KIND_SAME_SESSION in kinds
    # Complete linkage over three members: three unordered pairs.
    same_session = [l for l in memory.links.links_of(ids[0]) if l.kind == KIND_SAME_SESSION]
    assert len(same_session) == 2
    assert memory.links.stats("p1")["by_kind"][KIND_SAME_SESSION] == 3


def test_different_sessions_do_not_link_by_session(memory: MemorySystem) -> None:
    """Only ``consecutive`` may cross sessions -- that is the whole distinction."""
    first = write(memory, "会话 A 的记忆", session="sA")
    second = write(memory, "会话 B 的记忆", session="sB")

    kinds = {link.kind for link in memory.links.links_of(second)}
    assert kinds == {KIND_CONSECUTIVE}
    assert first in {l.src_id for l in memory.links.links_of(second)} | {
        l.dst_id for l in memory.links.links_of(second)
    }


def test_write_reports_isolated_memory_as_linked(memory: MemorySystem) -> None:
    """The diagnostic's own headline metric: no memory with a neighbour is isolated."""
    for i in range(5):
        write(memory, f"孤儿测试 {i}")
    stats = memory.links.stats("p1")
    assert stats["memories_total"] == 5
    assert stats["pct_memories_isolated"] == 0.0


# ── invariants ──────────────────────────────────────────────────────────────


def test_pair_is_stored_once_in_canonical_order(memory: MemorySystem) -> None:
    """One row per unordered pair: the two readings cannot drift apart."""
    a = write(memory, "记忆 A", session="s1")
    b = write(memory, "记忆 B", session="s1")

    rows = [l for l in memory.links.links_of(a) if {l.src_id, l.dst_id} == {a, b}]
    assert len(rows) == 1
    assert rows[0].src_id <= rows[0].dst_id


def test_linking_twice_is_a_no_op(memory: MemorySystem) -> None:
    a = write(memory, "记忆 A")
    b = write(memory, "记忆 B")

    assert memory.links.link_pair("p1", a, b, KIND_SAME_SESSION) is True
    assert memory.links.link_pair("p1", a, b, KIND_SAME_SESSION) is False
    assert memory.links.link_pair("p1", b, a, KIND_SAME_SESSION) is False


def test_self_link_is_refused(memory: MemorySystem) -> None:
    a = write(memory, "记忆 A")
    assert memory.links.link_pair("p1", a, a, KIND_CONSECUTIVE) is False


def test_ordered_helper_is_symmetric() -> None:
    assert _ordered("b", "a") == ("a", "b")
    assert _ordered("a", "b") == ("a", "b")


def test_neighbours_returns_adjacency_for_a_frontier(memory: MemorySystem) -> None:
    ids = [write(memory, f"记忆 {i}", session="s1") for i in range(3)]
    adj = memory.links.neighbours(ids)
    assert set(adj) == set(ids)
    assert all(adj[memory_id] for memory_id in ids)


# ── backfill ────────────────────────────────────────────────────────────────


def test_backfill_is_idempotent(memory: MemorySystem) -> None:
    """Re-running adds nothing -- including when the write path already did the work.

    The write path links as it writes, so a fresh store's backfill correctly
    reports ``added: 0``. The backfill's job is the *pre-existing* store, and its
    guarantee is "second run never grows the table".
    """
    for i in range(4):
        memory.remember(project_id="p1", summary=f"回填测试 {i}", session_key="s1")

    first = memory.links.backfill(project_id="p1")
    after_first = memory.store.scalar("SELECT count(*) FROM l2_links")
    second = memory.links.backfill(project_id="p1")

    assert first["added"] >= 0
    assert second["added"] == 0
    assert memory.store.scalar("SELECT count(*) FROM l2_links") == after_first


def test_backfill_does_not_touch_episodes_or_facts(memory: MemorySystem) -> None:
    memory.remember(
        project_id="p1",
        summary="带事实的记忆",
        facts=[{"head": "svc", "relation": "uses", "tail": "sqlite"}],
    )
    before_episodes = memory.store.scalar("SELECT count(*) FROM l2_episodes")
    before_facts = memory.store.scalar("SELECT count(*) FROM l3_edges")

    memory.links.backfill(project_id="p1")

    assert memory.store.scalar("SELECT count(*) FROM l2_episodes") == before_episodes
    assert memory.store.scalar("SELECT count(*) FROM l3_edges") == before_facts


def test_backfill_skips_oversized_session_groups(memory: MemorySystem) -> None:
    """A bulk import is not a session; complete linkage there must stay bounded.

    Regression: the cap was applied per write (``LIMIT``) instead of to the
    group, so membership kept adding links past the cap and reached 348 rows.
    The guarantee is now a hard ceiling: at most one clique over the first
    ``MAX_SESSION_GROUP`` members, and nothing added beyond it.
    """
    for i in range(MAX_SESSION_GROUP + 3):
        memory.remember(project_id="p1", summary=f"批量导入 {i}", session_key="bulk")

    ceiling = MAX_SESSION_GROUP * (MAX_SESSION_GROUP - 1) // 2
    count = memory.store.scalar(
        "SELECT count(*) FROM l2_links WHERE kind = ?", (KIND_SAME_SESSION,)
    )
    assert count == ceiling

    # Every pair touching the ceiling is a clique pair, so it is *upgraded* to
    # ``same_session`` rather than counted twice; the chain only survives past
    # the cap. Total rows are therefore the clique plus the tail, never a sum
    # that double-counts the overlap.
    chain = memory.store.scalar(
        "SELECT count(*) FROM l2_links WHERE kind = ?", (KIND_CONSECUTIVE,)
    )
    assert chain == (MAX_SESSION_GROUP + 3) - MAX_SESSION_GROUP


# ── isolation between projects ──────────────────────────────────────────────


def test_links_do_not_cross_projects(memory: MemorySystem) -> None:
    memory.ensure_project("p2")
    a = write(memory, "项目一的记忆")
    b = memory.remember(project_id="p2", summary="项目二的记忆")["memory_id"]

    memories = {l.src_id for l in memory.links.links_of(a)} | {
        l.dst_id for l in memory.links.links_of(a)
    }
    assert b not in memories


def test_stats_is_scoped_by_project(memory: MemorySystem) -> None:
    memory.ensure_project("p2")
    write(memory, "项目一记忆一")
    write(memory, "项目一记忆二")
    memory.remember(project_id="p2", summary="项目二记忆")

    assert memory.links.stats("p1")["memories_total"] == 2
    assert memory.links.stats("p2")["memories_total"] == 1