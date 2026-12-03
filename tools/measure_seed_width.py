"""What does narrowing ``seed_l`` cost in recall?

``docs/FOREST-CALIBRATION-EXPERIMENT.md`` found that the only lever which makes
the forest actually use structure is capacity: with ``seed_l=24`` the seeds fill
every slot at ``k=6``, so no chained node can enter; with ``seed_l=8`` three
bridged records enter and 12/12 stores satisfy the structural criteria. That
experiment deliberately did **not** measure the price. This one does.

The price has two halves and they must not be conflated:

``pool recall``
    Of the memories a query should reach (its *gold* set), how many are among
    the ``seed_l`` seeds? This is the ceiling: nothing downstream can select a
    memory the seed pool never saw. Narrowing ``seed_l`` can only lower it.

``delivered recall``
    Of the same gold set, how many are in what the caller finally receives?
    Structure can recover a gold memory that seeding missed, so this can stay
    flat or even improve while ``pool recall`` falls. That is the whole claim
    the forest makes, so it is the number that decides.

Gold sets are constructed rather than assumed, in three kinds:

``direct``
    The anchor that answers the query -- seedable, so it measures pure seed
    quality as ``seed_l`` narrows.

``bridged``
    Same session as the anchor, topic-disjoint from the query. Only structure
    can reach these, so they show what widening or narrowing costs there.

``neighbour``
    A related record within the same topic, i.e. the ordinary "near miss" a
    seed cut is expected to lose.

Usage::

    python tools/measure_seed_width.py
    python tools/measure_seed_width.py --seeds 12 --json out.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_system import MemoryConfig, MemorySystem  # noqa: E402
from memory_system.config import ForestConfig, L2Config  # noqa: E402
from memory_system.embedding import CallableEmbedding  # noqa: E402
from tools.measure_forest_semantics import (  # noqa: E402
    DIM,
    TOPICS,
    _nonce,
    semantic_embed,
)

#: ``seed_l`` values to compare. 24 is today's default; 8 is where the
#: calibration experiment found structure entering at k=6.
WIDTHS = [24, 16, 12, 8, 4]

#: Reader budget. Fixed so the comparison isolates ``seed_l``; the k=6 row is
#: the tight case where capacity decides everything.
K = 6


def _build_labelled_store(memory: MemorySystem, rng: random.Random) -> dict[str, Any]:
    """A store with an explicit gold set per question kind.

    Every record gets a unique nonce: L2 dedups on ``summary_hash``, and
    without it identical fixtures collapse into one row (measured -- three
    "bridged" records became a single memory on the first attempt).
    """
    memory.ensure_project("bench", display_name="bench")
    facts: dict[str, str] = {}

    def add(text: str, session: str | None = None) -> str:
        facts[text] = memory.remember(
            project_id="bench",
            summary=text,
            importance=0.9,
            event_type="fact",
            session_key=session,
        )["memory_id"]
        return facts[text]

    anchor_text = "billing invoice deploy cluster auth token scheduler queue"
    anchor = add(anchor_text, session="s-auth")

    # Same-topic neighbours: seedable, so a narrow seed_l may cut them. The
    # nonce has to be a *real* topic-bearing difference: a bare ``tagN`` word
    # carries no topic, so L2's dedup collapsed all six into one memory and the
    # neighbour denominator silently became 1.
    neighbours: list[str] = []
    spare_topics = [t for t in TOPICS if t not in {"billing", "invoice", "deploy", "cluster"}]
    for index in range(6):
        extra = spare_topics[index % len(spare_topics)]
        neighbours.append(
            add(
                f"billing invoice deploy cluster {extra} {_nonce(30 + index)}",
                session=f"s-nb-{index}",
            )
        )

    # Same session as the anchor, topic-disjoint: structure only.
    bridged: list[str] = []
    for index in range(3):
        bridged.append(add(f"jitter retry cache evict {_nonce(10 + index)}", session="s-auth"))

    # Filler so the store is not one cluster and the seed cut has real
    # competition to rank against.
    for index in range(24):
        topics = rng.sample(list(TOPICS), 3)
        add(" ".join(topics) + f" {_nonce(20 + index)}", session=f"s-fill-{index}")

    return {
        "query": anchor_text,
        "gold": {"direct": [anchor], "bridged": bridged, "neighbour": neighbours},
        "all": list(facts.values()),
    }


def _measure_width(
    width: int, seeds: int, k: int
) -> dict[str, Any]:
    from memory_system.candidate_graph import build_candidate_graph, seed_pool
    from memory_system.evidence import (
        candidates_from_graph,
        relations_from_verified,
        suppress_redundant,
        verify_edges,
    )
    from memory_system.forest import select

    kinds = ("direct", "bridged", "neighbour")
    pool_hits = {kind: 0 for kind in kinds}
    delivered_hits = {kind: 0 for kind in kinds}
    totals = {kind: 0 for kind in kinds}
    pool_sizes: list[int] = []

    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(seeds):
            cfg = MemoryConfig(
                db_path=Path(tmp) / f"w{width}-{seed}.db",
                l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
                forest=ForestConfig(seed_l=width),
            )
            memory = MemorySystem(
                cfg, embedding=CallableEmbedding(semantic_embed, DIM, identity=f"sem-{seed}")
            )
            try:
                meta = _build_labelled_store(memory, random.Random(seed))
                fcfg = cfg.forest
                retriever = memory.retriever
                seed_hits, truncated = seed_pool(
                    retriever.episodic, meta["query"], ["bench"], cfg=fcfg
                )
                seed_ids = {hit.episode.memory_id for hit in seed_hits}
                pool_sizes.append(len(seed_ids))

                graph = build_candidate_graph(
                    seed_hits,
                    episodic=retriever.episodic,
                    linker=retriever.links,
                    project_ids=["bench"],
                    cfg=fcfg,
                    seed_truncated=truncated,
                    query=meta["query"],
                )
                verified = verify_edges(graph, cfg=fcfg)
                candidates = candidates_from_graph(graph, cfg=fcfg, verified=verified)
                candidates, suppressed = suppress_redundant(candidates, graph, cfg=fcfg)
                if suppressed:
                    dropped = {memory_id for memory_id, _ in suppressed}
                    verified = [v for v in verified if v.node_id not in dropped]
                selection = select(
                    candidates,
                    relations_from_verified(verified),
                    k=min(k, fcfg.reader_max_items),
                    kappa=fcfg.kappa,
                    lam=fcfg.lam,
                )
                delivered = set(selection.nodes)

                for kind in kinds:
                    gold = set(meta["gold"][kind])
                    totals[kind] += len(gold)
                    pool_hits[kind] += len(gold & seed_ids)
                    delivered_hits[kind] += len(gold & delivered)
            finally:
                memory.close()

    def ratio(hits: int, total: int) -> float | None:
        return round(hits / total, 4) if total else None

    every_pool = sum(pool_hits.values())
    every_delivered = sum(delivered_hits.values())
    every_total = sum(totals.values())
    return {
        "seed_l": width,
        "mean_pool": round(statistics.mean(pool_sizes), 2) if pool_sizes else 0.0,
        "pool_recall_all": ratio(every_pool, every_total),
        "delivered_recall_all": ratio(every_delivered, every_total),
        "pool_recall": {kind: ratio(pool_hits[kind], totals[kind]) for kind in kinds},
        "delivered_recall": {
            kind: ratio(delivered_hits[kind], totals[kind]) for kind in kinds
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = [_measure_width(width, args.seeds, args.k) for width in WIDTHS]

    header = (
        f"{'seed_l':>7}{'pool':>7}{'pool-recall':>13}{'deliv-recall':>14}"
        f"{'direct':>9}{'bridged':>9}{'neighbour':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        delivered = row["delivered_recall"]
        print(
            f"{row['seed_l']:>7}{row['mean_pool']:>7.1f}"
            f"{row['pool_recall_all']:>13.2%}{row['delivered_recall_all']:>14.2%}"
            f"{delivered['direct']:>9.2%}{delivered['bridged']:>9.2%}"
            f"{delivered['neighbour']:>11.2%}"
        )

    print()
    print("pool-recall  = gold memories among the seed_l seeds (the ceiling)")
    print("deliv-recall = gold memories in what the solver finally selects")
    print("structure can lift delivered above pool; it can never lift pool.")

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nfull payload -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())