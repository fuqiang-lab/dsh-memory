"""Does recall cost track the archive or the bounded pool?

The paper's scalability claim is a *lifecycle* claim: query-time work must stay
bounded as the archive grows. This script measures that directly -- the same
query against stores of increasing size, for both selectors -- and reports the
per-stage breakdown so a regression can be attributed to a stage rather than to
"recall got slower".

It is a diagnostic, not a unit test: it writes real stores and takes ~minutes.
Run it after changing anything on the recall path.

    python tools/bench_forest_scale.py --sizes 500,2000,8000
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from memory_system import MemoryConfig, MemorySystem  # noqa: E402
from memory_system.config import ForestConfig, L2Config  # noqa: E402

#: Vocabulary the synthetic store draws from. Deliberately overlapping, because
#: a store where every memory is unique would make every query trivially easy
#: and hide the cost of a wide candidate pool.
SUBJECTS = ["billing", "auth", "scheduler", "cache", "gateway", "billing-retry", "auth-token"]
VERBS = ["deploys to", "depends on", "replaces", "caches", "forwards to", "validates"]
OBJECTS = ["eu-west", "redis", "kafka", "the runbook", "the legacy queue", "a feature flag"]


def _populate(system: MemorySystem, project: str, size: int) -> None:
    started = time.perf_counter()
    for i in range(size):
        subject = SUBJECTS[i % len(SUBJECTS)]
        verb = VERBS[(i // len(SUBJECTS)) % len(VERBS)]
        obj = OBJECTS[(i // 3) % len(OBJECTS)]
        system.remember(
            project_id=project,
            summary=f"{subject} {verb} {obj} in change {i}",
            importance=0.9,
            event_type="fact",
            # Sessions of 10, like a real work thread, so schema links exist.
            session_key=f"s{i // 10}",
        )
    elapsed = time.perf_counter() - started
    print(f"  populated {size:>6} memories in {elapsed:6.1f}s", flush=True)


def _time_recall(system: MemorySystem, project: str, query: str, *, forest: bool, runs: int) -> dict:
    samples: list[float] = []
    last = None
    for _ in range(runs):
        started = time.perf_counter()
        last = system.recall(
            query,
            project_id=project,
            k_l2=8,
            k_l3=0,
            forest=forest,
            legacy_topk=not forest,
        )
        samples.append((time.perf_counter() - started) * 1000)
    report = {
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(sorted(samples)[max(0, int(len(samples) * 0.95) - 1)], 2),
        "items": len(last.episodes) if last else 0,
        "stages": (last.forest or {}).get("graph", {}).get("timings_ms", {}) if last else {},
        "candidates": (last.forest or {}).get("candidates") if last else None,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="500,2000,8000")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--query", default="billing deploys to eu-west")
    args = parser.parse_args(argv)

    sizes = [int(part) for part in args.sizes.split(",") if part.strip()]
    rows = []
    for size in sizes:
        print(f"\n=== store size {size} ===", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            config = MemoryConfig(
                db_path=str(Path(tmp) / "bench.db"),
                l2=L2Config(base_stability_hours=1_000_000.0, reinforce_on_retrieve=False),
                forest=ForestConfig(),
            )
            with MemorySystem(config) as system:
                system.ensure_project("bench", display_name="bench")
                _populate(system, "bench", size)
                forest = _time_recall(system, "bench", args.query, forest=True, runs=args.runs)
                legacy = _time_recall(system, "bench", args.query, forest=False, runs=args.runs)
                rows.append((size, forest, legacy))
                print(f"  forest : median {forest['median_ms']:8.2f} ms  "
                      f"p95 {forest['p95_ms']:8.2f}  candidates {forest['candidates']}  "
                      f"items {forest['items']}", flush=True)
                print(f"  legacy : median {legacy['median_ms']:8.2f} ms  "
                      f"p95 {legacy['p95_ms']:8.2f}  items {legacy['items']}", flush=True)
                if forest["stages"]:
                    stages = ", ".join(f"{k}={v}" for k, v in forest["stages"].items())
                    print(f"  stages : {stages}", flush=True)

    print("\n=== verdict ===")
    first_size, first_forest, _ = rows[0]
    last_size, last_forest, _ = rows[-1]
    growth = last_forest["median_ms"] - first_forest["median_ms"]
    factor = last_size / first_size
    print(f"store grew {factor:.1f}x ({first_size} -> {last_size}); "
          f"forest recall changed by {growth:+.2f} ms "
          f"({first_forest['median_ms']:.2f} -> {last_forest['median_ms']:.2f})")
    print(f"candidate pool: {first_forest['candidates']} -> {last_forest['candidates']} "
          f"(config cap: {ForestConfig().candidate_m})")
    print("Expected shape: the pool stays pinned at the cap while the store grows, "
          "so recall time should grow sub-linearly (seed kNN is the only "
          "store-sized term).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())