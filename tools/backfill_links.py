"""Backfill ``l2_links`` on an existing store (additive, re-runnable).

The write path only links memories as they are created, so a store that predates
the links layer keeps its isolated memories. This fills them in from data the
rows already carry (``session_key``, write order) -- never by inspecting summary
text, so no link can assert something the store did not already record.

Safety:
* **Additive only.** Inserts into ``l2_links``; never updates or deletes an
  episode, a fact, or an existing link.
* **Idempotent.** ``INSERT OR IGNORE`` on a unique pair index, so re-running
  reports ``added: 0``.
* **Reversible.** ``--undo`` drops the links this tool's rules produce (by kind),
  restoring the previous state exactly.

Usage:
    python tools/backfill_links.py --dry-run
    python tools/backfill_links.py --project fuqiang-lab-dsh-memory
    python tools/backfill_links.py --all-projects
    python tools/backfill_links.py --undo --all-projects
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from memory_system.config import MemoryConfig  # noqa: E402
from memory_system.storage import Store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=None, help="memory home (default ~/.dsh/memory)")
    parser.add_argument("--project", default=None)
    parser.add_argument("--all-projects", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="report what would be added")
    parser.add_argument("--undo", action="store_true", help="remove the links this tool writes")
    args = parser.parse_args(argv)

    home = Path(args.home) if args.home else Path.home() / ".dsh" / "memory"
    config = MemoryConfig.for_home(home)
    if not Path(config.db_path).exists():
        print(f"no store at {config.db_path}", file=sys.stderr)
        return 2

    # ``load_vec=False``: linking reads no vectors, and this must not pay to load
    # the extension or warm vec0 tables on someone's live database.
    store = Store(config, load_vec=False)
    report: dict = {}
    try:
        from memory_system.links import KIND_CONSECUTIVE, KIND_SAME_SESSION, EpisodeLinker

        linker = EpisodeLinker(store)
        project_id = args.project if not args.all_projects else None

        if args.undo:
            where = "WHERE project_id = ?" if project_id else ""
            params = (project_id,) if project_id else ()
            before = store.scalar("SELECT count(*) FROM l2_links", (), default=0) or 0
            store.execute(
                f"DELETE FROM l2_links {where + ' AND' if where else 'WHERE'} kind IN (?,?)",
                (*params, KIND_SAME_SESSION, KIND_CONSECUTIVE),
            )
            after = store.scalar("SELECT count(*) FROM l2_links", (), default=0) or 0
            print(json.dumps({"undone": int(before) - int(after), "links_before": before,
                              "links_after": after}, ensure_ascii=False, indent=2))
            return 0

        if args.dry_run:
            # A dry run must not write: compute the counts, then let the
            # exception roll the transaction back.
            with store.transaction():
                report = linker.backfill(project_id=project_id)
                raise _Rollback()

        with store.transaction():
            report = linker.backfill(project_id=project_id)
        report["stats"] = linker.stats(project_id)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except _Rollback:
        print(json.dumps({"dry_run": True, **report, "note": "rolled back, nothing written"},
                         ensure_ascii=False, indent=2))
        return 0
    finally:
        store.close()


class _Rollback(Exception):
    """Sentinel: leave the dry-run transaction without committing."""


if __name__ == "__main__":
    raise SystemExit(main())