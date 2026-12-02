"""Restore archived L2 rows to the state the new decay constant implies.

Why this is not just ``UPDATE state='active'``
----------------------------------------------
``state`` is a *cache* of ``R = exp(-Δt/S)``. Writing ``active`` into it while
``R`` still says ``0.001`` would make the column lie: recall computes ``R`` live
and filters on it (``l2.search``), while the list view filters on the cached
column, so the two would disagree and a "restored" memory would still be
unreachable. Restoring therefore means moving what the decay measures.

The lever is ``last_access``: ``R = exp(-Δt/S)`` with ``S = stability_days*24 *
importance * (1 + 0.5*ln(1+access_count))``. Setting ``last_access`` to *now*
gives ``R = 1`` for every row, which is what "this memory is live again" means.
It is the only honest option -- the alternative (inflating ``access_count``)
claims the user retrieved something they did not.

Scope: only rows whose ``state`` is exactly ``archived``. ``dormant`` rows are
already reachable through ``include_dormant`` and are left untouched.

Usage:
    python tools/restore_archived.py --dry-run
    python tools/restore_archived.py
    python tools/restore_archived.py --undo        # to the backup it wrote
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
from memory_system.storage import Store, to_iso, utcnow  # noqa: E402

BACKUP_KEY = "restore.archived_backup"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--undo", action="store_true")
    args = parser.parse_args(argv)

    home = Path(args.home) if args.home else Path.home() / ".dsh" / "memory"
    config = MemoryConfig.for_home(home)
    store = Store(config, load_vec=False)
    try:
        if args.undo:
            raw = store.get_meta(BACKUP_KEY)
            if raw is None:
                print(json.dumps({"error": "no backup recorded"}, indent=2))
                return 2
            backup = json.loads(raw)
            with store.transaction():
                for memory_id, last_access, state in backup["rows"]:
                    store.execute(
                        "UPDATE l2_episodes SET last_access = ?, state = ? WHERE memory_id = ?",
                        (last_access, state, memory_id),
                    )
            print(json.dumps({"restored": len(backup["rows"])}, ensure_ascii=False, indent=2))
            return 0

        where = "WHERE state = 'archived'"
        params: tuple = ()
        if args.project:
            where += " AND project_id = ?"
            params = (args.project,)

        rows = store.query(
            f"SELECT memory_id, last_access, state FROM l2_episodes {where}", params
        )
        if not rows:
            print(json.dumps({"archived": 0, "note": "nothing to restore"}, indent=2))
            return 0

        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "would_restore": len(rows),
                        "stability_days": config.l2.base_stability_hours / 24.0,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        # Record how to undo, before changing anything.
        store.set_meta(
            BACKUP_KEY,
            json.dumps(
                {"at": to_iso(utcnow()), "rows": [[r["memory_id"], r["last_access"], r["state"]] for r in rows]}
            ),
        )
        now = to_iso(utcnow())
        with store.transaction():
            store.execute(
                f"UPDATE l2_episodes SET last_access = ?, state = 'active', updated_at = ? {where}",
                (now, now, *params),
            )
        after = store.query("SELECT state, count(*) n FROM l2_episodes GROUP BY state")
        print(
            json.dumps(
                {
                    "restored": len(rows),
                    "state_after": {r["state"]: r["n"] for r in after},
                    "stability_days": config.l2.base_stability_hours / 24.0,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())