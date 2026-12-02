"""Does the evidence forest change real recall, and does it change it for the better?

Runs the same queries through the live pipeline twice -- ``forest=False`` and
``forest=True`` -- and reports what each returned. The interesting numbers are
not "did the lists differ" but:

* **new memories surfaced**: memories the forest picked that point-wise ranking
  did NOT return, i.e. the actual claim under test ("recovers low-ranked
  evidence");
* **memories dropped**: what it cost to admit them;
* **latency**: the selector is O(pool^2 · E log E) for the 1-swap stage.

Queries come from real memory summaries (a summary standing in for a question),
so each has a defensible notion of "the right neighbourhood".

Usage:
    python tools/measure_forest_recall.py --project fuqiang-lab-dsh-memory
    python tools/measure_forest_recall.py --all-projects --limit 60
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
from memory_system.retrieval import SearchOptions  # noqa: E402
from memory_system.storage import Store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--all-projects", action="store_true")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args(argv)

    home = Path(args.home) if args.home else Path.home() / ".dsh" / "memory"
    config = MemoryConfig.for_home(home)
    store = Store(config, load_vec=False)
    try:
        from memory_system import MemorySystem

        with MemorySystem(config) as memory:
            if args.project:
                projects = [args.project]
            else:
                projects = [
                    r[0]
                    for r in store.query(
                        "SELECT project_id, count(*) n FROM l2_episodes "
                        "GROUP BY project_id ORDER BY n DESC"
                    )
                ]
            if not args.all_projects:
                projects = projects[:1]

            rows = store.query(
                "SELECT memory_id, project_id, summary FROM l2_episodes "
                f"WHERE project_id IN ({','.join('?' for _ in projects)}) "
                "AND summary IS NOT NULL ORDER BY ord DESC LIMIT ?",
                (*projects, args.limit),
            )

            gained = lost = same = 0
            added_ids: list[str] = []
            dropped_ids: list[str] = []
            plain_ms: list[float] = []
            forest_ms: list[float] = []
            forest_components: list[int] = []
            forest_edges: list[int] = []

            for row in rows:
                query = row["summary"]
                plain = memory.recall(
                    query,
                    project_id=row["project_id"],
                    k_l2=args.k,
                    k_l3=0,
                    forest=False,
                )
                forested = memory.recall(
                    query,
                    project_id=row["project_id"],
                    k_l2=args.k,
                    k_l3=0,
                    forest=True,
                )
                plain_ids = {h.episode.memory_id for h in plain.episodes}
                forest_ids = {h.episode.memory_id for h in forested.episodes}
                plain_ms.append(plain.timings_ms.get("total", 0.0))
                forest_ms.append(forested.timings_ms.get("total", 0.0))
                if forested.forest:
                    forest_components.append(forested.forest.get("components", 0))
                    forest_edges.append(len(forested.forest.get("edges", [])))

                new = forest_ids - plain_ids
                gone = plain_ids - forest_ids
                if new:
                    gained += 1
                    added_ids.extend(new)
                if gone:
                    lost += 1
                    dropped_ids.extend(gone)
                if not new and not gone and plain_ids:
                    same += 1

            report = {
                "home": str(home),
                "projects": projects,
                "queries": len(rows),
                "k": args.k,
                "queries_with_new_memories": gained,
                "queries_with_dropped_memories": lost,
                "queries_identical": same,
                "distinct_memories_added": len(set(added_ids)),
                "distinct_memories_dropped": len(set(dropped_ids)),
                "mean_components": round(statistics.mean(forest_components), 2)
                if forest_components
                else None,
                "mean_edges": round(statistics.mean(forest_edges), 2) if forest_edges else None,
                "latency_plain_ms": round(statistics.mean(plain_ms), 2) if plain_ms else None,
                "latency_forest_ms": round(statistics.mean(forest_ms), 2) if forest_ms else None,
            }
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())