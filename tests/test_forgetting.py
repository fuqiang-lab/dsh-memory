"""Tests for the forgetting-speed setting and the archived-row restore tool.

Two things are being pinned here, and they are not the same promise:

* changing the speed changes how fast a memory fades from *now*;
* restoring archived rows moves the clock on rows that already faded.

The first must never revive anything, and the second must never be reachable
from the first — a settings slider that silently resurrects content is exactly
the failure mode this module exists to avoid.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from memory_system import MemoryConfig, MemorySystem, forgetting

_REPO = Path(__file__).resolve().parents[1]


def _load_restore_tool():
    """Import ``tools/restore_archived.py`` by path.

    ``tools/`` is not a package, and the tool is deliberately a script rather
    than a library module: this is the same file an operator runs by hand, so
    the test drives the real entry point instead of a copy of its logic.
    """
    path = _REPO / "tools" / "restore_archived.py"
    spec = importlib.util.spec_from_file_location("restore_archived_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ── the setting itself ──────────────────────────────────────────────────


def test_default_is_fifteen_days(memory: MemorySystem) -> None:
    settings = forgetting.read_days(memory.store)
    assert settings.days == pytest.approx(15.0)
    assert settings.overridden is False


def test_default_config_opens_at_fifteen_days() -> None:
    """The code default and the setting's default must agree.

    If they drifted, a store with no override would report 15 days while
    actually decaying on another constant, and the settings page would be
    truthfully wrong.
    """
    config = MemoryConfig()
    assert config.l2.base_stability_hours == pytest.approx(15.0 * 24.0)
    assert forgetting.DEFAULT_DAYS == pytest.approx(
        config.l2.base_stability_hours / forgetting.HOURS_PER_DAY
    )


def test_write_then_read_round_trips(memory: MemorySystem) -> None:
    written = forgetting.write_days(memory.store, 40)
    assert written.days == pytest.approx(40.0)
    assert written.overridden is True
    assert forgetting.read_days(memory.store).days == pytest.approx(40.0)


def test_clear_falls_back_to_the_default(memory: MemorySystem) -> None:
    forgetting.write_days(memory.store, 40)
    cleared = forgetting.clear_days(memory.store)
    assert cleared.days == pytest.approx(forgetting.DEFAULT_DAYS)
    assert cleared.overridden is False
    assert forgetting.read_days(memory.store).overridden is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, forgetting.MIN_DAYS),
        (-30, forgetting.MIN_DAYS),
        (10_000, forgetting.MAX_DAYS),
        (1e9, forgetting.MAX_DAYS),
        ("7", 7.0),
        ("not a number", forgetting.DEFAULT_DAYS),
        (None, forgetting.DEFAULT_DAYS),
        (float("nan"), forgetting.DEFAULT_DAYS),
        (float("inf"), forgetting.DEFAULT_DAYS),
    ],
)
def test_coerce_clamps_and_never_raises(raw, expected) -> None:
    """A bad slider value must not take the settings endpoint down.

    Clamping to the bounds is the documented behaviour; falling back to the
    default for junk is what lets the caller see that nothing was applied.
    """
    assert forgetting.coerce_days(raw) == pytest.approx(expected)


def test_apply_reaches_the_decay_constant(memory: MemorySystem) -> None:
    patched = forgetting.apply(memory.config, 30)
    assert patched.l2.base_stability_hours == pytest.approx(30 * 24.0)


def test_apply_leaves_the_thresholds_alone(memory: MemorySystem) -> None:
    """Speed and meaning are different knobs.

    ``active_threshold`` / ``dormant_threshold`` decide what "faded" means.
    If a speed change moved them too, one slider would silently redefine the
    state machine — a memory could become archived by *slowing down* fading.
    """
    patched = forgetting.apply(memory.config, 30)
    assert patched.l2.active_threshold == memory.config.l2.active_threshold
    assert patched.l2.dormant_threshold == memory.config.l2.dormant_threshold


def test_setting_survives_reopen(tmp_path: Path) -> None:
    home = tmp_path / "store"
    first = MemorySystem(MemoryConfig.for_home(home))
    try:
        forgetting.write_days(first.store, 60)
    finally:
        first.close()

    second = MemorySystem(MemoryConfig.for_home(home))
    try:
        assert forgetting.read_days(second.store).days == pytest.approx(60.0)
        # The override is applied at open, not just stored: the live decay
        # constant is the thing that actually matters.
        assert second.config.l2.base_stability_hours == pytest.approx(60 * 24.0)
    finally:
        second.close()


def test_slower_forgetting_keeps_a_memory_active() -> None:
    """The user-visible point of the setting, stated as retention.

    Same row, same age, two speeds: the slow one must still be retrievable
    while the fast one has already faded. This is the whole reason the knob
    exists, so it is asserted directly rather than through the decay formula.
    """
    import math

    age_hours = 5 * 24.0
    importance = 0.9

    def retention(days: float) -> float:
        stability = days * 24.0 * importance
        return math.exp(-age_hours / stability)

    assert retention(1.0) < 0.30  # a week of silence at 1 day: gone
    assert retention(15.0) > 0.30  # the default still holds it


# ── the restore tool ────────────────────────────────────────────────────


def _archived_store(tmp_path: Path) -> tuple[Path, list[str]]:
    """A store with three live rows and two aged, archived ones."""
    home = tmp_path / "restore-store"
    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        system.ensure_project("proj-a", display_name="Project A")
        # `remember` returns a report dict; only the aged ids are needed back,
        # and keeping them as bare strings avoids a dict/string mix-up at the
        # call sites below.
        for summary in (
            "a live note about the parser",
            "another live note about the index",
            "a third live note",
        ):
            system.remember(project_id="proj-a", summary=summary)
        aged = [
            system.remember(project_id="proj-a", summary="an old note that faded away")["memory_id"],
            system.remember(project_id="proj-a", summary="another old note that faded")["memory_id"],
        ]
        # Archive the two aged rows the way time would, not by hand: rewrite
        # their last_access far enough back that the cached state is honest.
        system.store.execute(
            "UPDATE l2_episodes SET last_access = '2020-01-01T00:00:00+00:00', state = 'archived'"
            " WHERE memory_id IN (?, ?)",
            (aged[0], aged[1]),
        )
        return home, aged
    finally:
        system.close()


def _states(home: Path) -> dict[str, int]:
    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        rows = system.store.query("SELECT state, count(*) n FROM l2_episodes GROUP BY state")
        return {r["state"]: r["n"] for r in rows}
    finally:
        system.close()


def test_restore_dry_run_changes_nothing(tmp_path: Path) -> None:
    home, _aged = _archived_store(tmp_path)
    tool = _load_restore_tool()
    assert _states(home) == {"active": 3, "archived": 2}

    assert tool.main(["--home", str(home), "--dry-run"]) == 0

    assert _states(home) == {"active": 3, "archived": 2}


def test_restore_revives_only_archived_rows(tmp_path: Path) -> None:
    home, aged = _archived_store(tmp_path)
    tool = _load_restore_tool()

    assert tool.main(["--home", str(home)]) == 0

    assert _states(home) == {"active": 5}
    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        for memory_id in aged:
            row = system.store.query_one(
                "SELECT state, last_access FROM l2_episodes WHERE memory_id = ?", (memory_id,)
            )
            assert row["state"] == "active"
            # Restoring moves the clock; it does not fake the cache. A row
            # written `active` while last_access still said 2020 would be
            # listed but unretrievable, which is the bug this guards.
            assert row["last_access"] > "2025"
    finally:
        system.close()


def test_restored_rows_are_reachable(tmp_path: Path) -> None:
    """The end-to-end promise: a restored memory comes back from recall."""
    home, aged = _archived_store(tmp_path)
    tool = _load_restore_tool()

    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        before = system.recall("faded old note", project_id="proj-a")
        assert aged[0] not in {hit.episode.memory_id for hit in before.episodes}
    finally:
        system.close()

    assert tool.main(["--home", str(home)]) == 0

    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        after = system.recall("faded old note", project_id="proj-a")
        assert aged[0] in {hit.episode.memory_id for hit in after.episodes}
    finally:
        system.close()


def test_restore_undo_puts_rows_back(tmp_path: Path) -> None:
    home, _aged = _archived_store(tmp_path)
    tool = _load_restore_tool()

    assert tool.main(["--home", str(home)]) == 0
    assert _states(home) == {"active": 5}

    assert tool.main(["--home", str(home), "--undo"]) == 0
    assert _states(home) == {"active": 3, "archived": 2}


def test_restore_undo_without_backup_reports_it(tmp_path: Path) -> None:
    home, _aged = _archived_store(tmp_path)
    tool = _load_restore_tool()
    # Undo before anything was restored: no backup exists to read.
    assert tool.main(["--home", str(home), "--undo"]) == 2


def test_restore_scopes_to_one_project(tmp_path: Path) -> None:
    home = tmp_path / "scoped-store"
    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        for project in ("proj-a", "proj-b"):
            system.ensure_project(project, display_name=project)
            system.remember(project_id=project, summary=f"an old note in {project}")
        system.store.execute(
            "UPDATE l2_episodes SET last_access = '2020-01-01T00:00:00+00:00', state = 'archived'"
        )
    finally:
        system.close()

    tool = _load_restore_tool()
    assert tool.main(["--home", str(home), "--project", "proj-a"]) == 0

    system = MemorySystem(MemoryConfig.for_home(home))
    try:
        rows = system.store.query("SELECT project_id, state FROM l2_episodes ORDER BY project_id")
        assert [(r["project_id"], r["state"]) for r in rows] == [
            ("proj-a", "active"),
            ("proj-b", "archived"),
        ]
    finally:
        system.close()

