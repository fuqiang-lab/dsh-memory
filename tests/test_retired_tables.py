"""The store drops table layouts this build no longer uses.

Two separate paths are exercised because they fail for different reasons:
plain tables can be dropped on any connection, while ``vec0`` virtual tables
first need the sqlite-vec module loaded or SQLite answers "no such module".
"""

from __future__ import annotations

import pytest

from memory_system import MemoryConfig, MemorySystem
from memory_system.storage import RETIRED_VEC_TABLES, _DROPPED_TABLES


def _tables(memory: MemorySystem) -> set[str]:
    return {
        r["name"]
        for r in memory.store.query("SELECT name FROM sqlite_master WHERE type='table'")
    }


def test_retired_tables_are_gone_on_a_fresh_store(memory: MemorySystem):
    tables = _tables(memory)
    assert not tables & set(_DROPPED_TABLES)
    assert not tables & set(RETIRED_VEC_TABLES)


def test_retired_tables_from_an_older_layout_are_dropped(tmp_path):
    db = tmp_path / "memory.db"
    config = MemoryConfig(db_path=db)
    config.embedding.dim = 64
    MemorySystem(config).close()

    # Recreate the pre-refactor layout: one plain table with rows and one vec0
    # table, both of which the current build must remove on open.
    import sqlite3

    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE l4_skills (skill_id TEXT PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO l4_skills VALUES ('s1', 'legacy')")
    con.execute("CREATE TABLE l3_communities (community_id TEXT PRIMARY KEY)")
    try:
        import sqlite_vec  # type: ignore

        con.enable_load_extension(True)
        sqlite_vec.load(con)
        con.execute("CREATE VIRTUAL TABLE vec_l4_skill USING vec0(embedding float[64])")
        con.commit()
        con.enable_load_extension(False)
        has_vec = True
    except Exception:  # noqa: BLE001 - the vec half is skipped without the module
        has_vec = False
    con.commit()
    con.close()

    with MemorySystem(config) as memory:
        tables = _tables(memory)
        assert "l4_skills" not in tables
        assert "l3_communities" not in tables
        if has_vec:
            assert "vec_l4_skill" not in tables
        else:  # pragma: no cover - only when sqlite-vec is installed
            pytest.skip("sqlite-vec unavailable; vec0 drop path not exercised")
        # The live layers still work after the drops.
        memory.remember(project_id="p", summary="still writable after the drops")
        assert memory.recent_episodes("p")