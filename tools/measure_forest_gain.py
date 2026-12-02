"""Is the forest's selection *better*, or merely different?

The previous tool answers "did the list change". That is not the claim under
test -- a selector that shuffles randomly also changes lists. This measures the
thing the paper actually claims, on data we can verify:

For each query (a real memory summary), gold = **the session it came from** (the
other memories recorded during the same piece of work). Then:

    Recall@k  point-wise   vs   Recall@k  forest

Why session-mates are a fair gold here: ``l2_links`` was built from
``session_key`` and write order, so the forest *can* reach this gold by
construction -- which means a positive result is not proof of anything, only a
negative result is informative. That asymmetry is the point: if the forest cannot
beat point-wise selection even on the gold its own edges are built from, the
structure adds nothing for real questions and must stay opt-in.

Usage:
    python tools/measure_forest_gain.py --limit 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from memory_system.config import MemoryConfig  # noqa: E402
from memory_system.storage import Store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=None)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args(argv)

    home = Path(args.home) if args.home else Path.home() / ".dsh" / "memory"
    config = MemoryConfig.for_home(home)
    store = Store(config, load_vec=False)
    try:
        from memory_system import MemorySystem

        rows = store.query(
            "SELECT memory_id, project_id, session_key, summary FROM l2_episodes "
            # Only live rows: recall excludes archived by default, so using a
            # decayed summary as the question measures the state filter, not the
            # selector (it produced a 1.07-items-per-query average that had
            # nothing to do with either path).
            "WHERE session_key IS NOT NULL AND summary IS NOT NULL AND state != 'archived' "
            "ORDER BY ord DESC LIMIT ?",
            (args.limit,),
        )
        # session -> member ids, computed once
        groups: dict[tuple[str, str], set[str]] = {}
        for r in store.query(
            "SELECT project_id, session_key, memory_id FROM l2_episodes "
            "WHERE session_key IS NOT NULL"
        ):
            groups.setdefault((r["project_id"], r["session_key"]), set()).add(
                r["memory_id"]
            )

        with MemorySystem(config) as memory:
            plain_r, forest_r = [], []
            plain_sizes, forest_sizes = [], []
            usable = 0
            for row in rows:
                gold = groups.get((row["project_id"], row["session_key"]), set()) - {
                    row["memory_id"]
                }
                if not gold:
                    continue
                usable += 1
                q = row["summary"]
                p = memory.recall(q, project_id=row["project_id"], k_l2=args.k, k_l3=0, forest=False)
                f = memory.recall(q, project_id=row["project_id"], k_l2=args.k, k_l3=0, forest=True)
                pids = {h.episode.memory_id for h in p.episodes}
                fids = {h.episode.memory_id for h in f.episodes}
                plain_r.append(len(gold & pids) / len(gold))
                forest_r.append(len(gold & fids) / len(gold))
                plain_sizes.append(len(pids))
                forest_sizes.append(len(fids))

            if not usable:
                print(json.dumps({"queries": 0, "note": "no query had session-mates"}, indent=2))
                return 0

            gain = [f - p for p, f in zip(plain_r, forest_r)]
            report = {
                "home": str(home),
                "queries": usable,
                "k": args.k,
                "recall_pointwise": round(100 * statistics.mean(plain_r), 2),
                "recall_forest": round(100 * statistics.mean(forest_r), 2),
                "delta_points": round(100 * statistics.mean(gain), 3),
                "queries_improved": sum(1 for g in gain if g > 1e-9),
                "queries_worsened": sum(1 for g in gain if g < -1e-9),
                "mean_selected_pointwise": round(statistics.mean(plain_sizes), 2),
                "mean_selected_forest": round(statistics.mean(forest_sizes), 2),
            }
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())