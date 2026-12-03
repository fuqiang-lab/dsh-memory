"""Compare candidate re-calibrations of the evidence-forest utility scale.

The measurement in ``docs/FOREST-SEMANTIC-MEASUREMENT.md`` showed the forest
never adopts a structurally-reached node: at equal cardinality a seed
(``p≈0.891``) beats a bridged node (``p≈0.095``) by ``-0.738`` even after the
edge gain. This tool asks the next question: *which* knob, and by how much,
changes that -- and what it costs.

Three calibration families are compared against the current defaults:

``baseline``
    Today's values, as the control.

``support``
    Raise ``structural_support_floor`` / ``anchor_support_ceiling`` so a
    structure-reached node is worth more. The ceiling is what keeps
    ``p < κ`` for expansions, so raising it trades "structure can compete"
    against the failure mode recorded on 2026-12-02: an expansion that clears
    κ opens its own chain and costs its anchor a slot.

``tau``/``delta``
    Soften the sigmoid so the ``p`` band is compressed instead of shifting it.
    A lower ``tau`` narrows the gap between seeds and expansions without
    pushing expansions over κ.

``lam``
    Lower the per-edge uncertainty penalty, which is the *other* half of the
    adoption test (``p_x ≥ λ·c_e``, see ``evidence.can_adopt``).

Every configuration is judged by the same criteria the measurement already
uses, plus two safety checks that must not regress:

* ``via_anchor > 0`` and ``components < returned`` -- structure actually used;
* the anchor is still present, and no returned memory is an orphaned child
  (a child whose anchor was dropped) -- the 2026-12-02 failure mode.

Usage::

    python tools/compare_forest_calibration.py
    python tools/compare_forest_calibration.py --seeds 8 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_system import MemoryConfig, MemorySystem  # noqa: E402
from memory_system.config import ForestConfig, L2Config  # noqa: E402
from memory_system.embedding import CallableEmbedding  # noqa: E402
from tools.measure_forest_semantics import DIM, _build_store, semantic_embed  # noqa: E402

#: (name, ForestConfig overrides, one-line rationale)
CANDIDATES: list[tuple[str, dict[str, Any], str]] = [
    ("baseline", {}, "current defaults — the control"),
    (
        "baseline, k=16 (spare capacity)",
        {"reader_max_items": 16},
        "k above the seed count lets structure enter at all",
    ),
    (
        "tau 6.0→3.0, k=16",
        {"tau": 3.0, "reader_max_items": 16},
        "compress the band so expansions score closer to seeds",
    ),
    (
        "tau 6.0→1.5, k=16",
        {"tau": 1.5, "reader_max_items": 16},
        "compress harder",
    ),
    (
        "lam 0.1→0.02, k=16",
        {"lam": 0.02, "reader_max_items": 16},
        "cheaper edges: adoption test p_x ≥ λ·c_e gets easier",
    ),
    (
        "lam 0.02 + tau 3.0, k=16",
        {"lam": 0.02, "tau": 3.0, "reader_max_items": 16},
        "both halves of the arithmetic moved together",
    ),
    (
        "kappa 0.12→0.05, k=16",
        {"kappa": 0.05, "reader_max_items": 16},
        "cheaper chain opening",
    ),
    (
        "seed_l 24→8, k=6",
        {"seed_l": 8},
        "fewer seeds, so k binds less — structure competes for slots",
    ),
]


def _solver_view(
    memory: MemorySystem, fcfg: ForestConfig, meta: dict[str, Any], limit: int
) -> dict[str, Any]:
    """Replay seed → graph → verify → candidates → select for one store.

    Returns the solver's own node set, so a calibration can be judged on what
    the objective admits rather than on what survives the reader budget.
    """
    from memory_system.candidate_graph import build_candidate_graph, seed_pool
    from memory_system.evidence import (
        candidates_from_graph,
        relations_from_verified,
        suppress_redundant,
        verify_edges,
    )
    from memory_system.forest import select

    retriever = memory.retriever
    seeds, truncated = seed_pool(retriever.episodic, meta["query"], ["bench"], cfg=fcfg)
    if not seeds:
        return {"ids": [], "via": {}, "verified_edges": 0, "components": 0, "objective": 0.0}
    graph = build_candidate_graph(
        seeds,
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
    relations = relations_from_verified(verified)
    # The reader cap is what the calibration under test actually moves, so it is
    # read here rather than passed in.
    k = min(limit, fcfg.reader_max_items)
    selection = select(
        candidates, relations, k=k, kappa=fcfg.kappa, lam=fcfg.lam
    )
    via = {v.node_id: v.anchor_id for v in verified}
    return {
        "ids": list(selection.nodes),
        "via": via,
        "verified_edges": len(verified),
        "components": selection.components,
        "objective": selection.objective,
    }


def _run_config(
    overrides: dict[str, Any], seeds: int, limit: int
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(seeds):
            path = Path(tmp) / f"cfg-{seed}.db"
            base = ForestConfig(**overrides)
            config = MemoryConfig(
                db_path=path,
                l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
                forest=base,
            )
            memory = MemorySystem(
                config, embedding=CallableEmbedding(semantic_embed, DIM, identity=f"sem-{seed}")
            )
            try:
                import random

                meta = _build_store(memory, random.Random(seed))
                # Measure the *solver's* choice, not the final reader list.
                # The transport trims the result to ``k_l2`` and, because the
                # serialization orders anchors first, a run of isolated nodes
                # leaves exactly one memory visible -- which made every
                # configuration look identical (all 1.0 returned). The question
                # here is whether the objective would admit a chained node at
                # all, so the stages are replayed and scored directly.
                stages = _solver_view(memory, config.forest, meta, limit)
                ids = stages["ids"]
                anchor = meta["anchor"]
                rows.append(
                    {
                        "returned": len(ids),
                        "bridged": len(set(ids) & set(meta["bridged"])),
                        "anchor_kept": anchor in ids,
                        "orphans": sum(
                            1
                            for memory_id in ids
                            if stages["via"].get(memory_id)
                            and stages["via"][memory_id] not in ids
                        ),
                        "verified_edges": stages["verified_edges"],
                        "components": stages["components"],
                        "via_anchor": sum(1 for value in stages["via"].values() if value),
                        "degraded": None,
                        "structural": bool(
                            stages["verified_edges"] > 0
                            and stages["components"] < len(ids)
                            and any(stages["via"].values())
                        ),
                        "objective": stages["objective"],
                    }
                )
            finally:
                memory.close()
    return {"rows": rows}


def summarise(name: str, payload: dict[str, Any], total: int) -> dict[str, Any]:
    rows = payload["rows"]

    def mean(key: str) -> float:
        return sum(row[key] for row in rows) / total if rows else 0.0

    return {
        "name": name,
        "returned": mean("returned"),
        "bridged": mean("bridged"),
        "anchor_kept": sum(1 for row in rows if row["anchor_kept"]),
        "orphans": sum(row["orphans"] for row in rows),
        "structural": sum(1 for row in rows if row["structural"]),
        "via_anchor": mean("via_anchor"),
        "degraded": sum(1 for row in rows if row["degraded"]),
        "objective": mean("objective"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    for name, overrides, _why in CANDIDATES:
        payload = _run_config(overrides, args.seeds, args.limit)
        results.append(summarise(name, payload, args.seeds))

    header = f"{'configuration':38}{'nodes':>7}{'bridged':>9}{'struct':>8}{'via':>6}{'anchor':>8}{'orphan':>8}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['name']:38}{row['returned']:>7.1f}{row['bridged']:>9.1f}"
            f"{row['structural']:>5}/{args.seeds:<3}{row['via_anchor']:>5.1f}"
            f"{row['anchor_kept']:>5}/{args.seeds:<3}{row['orphans']:>8}"
        )

    print()
    print("how to read it:")
    print("  struct   — stores satisfying via_anchor>0 and components<returned")
    print("  orphan   — returned memories whose anchor is missing (must stay 0)")
    print("  anchor   — stores where the anchor itself survived")

    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nfull payload -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())