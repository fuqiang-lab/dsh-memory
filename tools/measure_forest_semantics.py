"""Measure what the evidence forest actually recovers, on a semantic store.

The live store on this machine runs a hash embedding, where cosine similarity
carries no meaning (0.25-0.47 regardless of content), so it cannot answer the
question "is the forest better than top-K". This tool answers it on a synthetic
store whose vectors are *semantically* meaningful by construction:

* each record carries a topic vector, so lexical and semantic similarity agree;
* a *bridge* record shares its session with a target anchor, so the store has
  real ``l2_links`` structure for the forest to find;
* some records are deliberately unrelated to the query ("relational evidence",
  paper §4.4.1): top-K cannot rank them, only the structure can reach them;
* some records are near-duplicates of an anchor, so the forest has something to
  suppress and top-K has a slot to waste.

Judgement follows the criteria recorded on 2026-12-02, not the returned count:
``verified_edges > 0``, ``edges`` non-empty, ``components < items`` and a
``via_anchor`` hit. A result that merely *contains* the target is not evidence
the forest worked -- a child node can exceed kappa, open its own chain and push
the anchor out, and the memory still "appears in the results".

Usage::

    python tools/measure_forest_semantics.py            # default seeds
    python tools/measure_forest_semantics.py --seeds 24 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_system import MemoryConfig, MemorySystem  # noqa: E402
from memory_system.config import L2Config  # noqa: E402
from memory_system.embedding import CallableEmbedding  # noqa: E402

DIM = 128

#: Topic vocabulary. A record's vector is the sum of its topics' unit vectors,
#: so two records about the same topics are close and two about different ones
#: are far -- which is exactly what a good embedding provider would do.
TOPICS = {
    "billing": 0, "invoice": 1, "deploy": 2, "cluster": 3, "auth": 4,
    "token": 5, "scheduler": 6, "queue": 7, "search": 8, "index": 9,
    "forest": 10, "evidence": 11, "budget": 12, "truncate": 13, "lesson": 14,
    "prompt": 15, "jitter": 16, "retry": 17, "cache": 18, "evict": 19,
    "migration": 20, "schema": 21, "rollback": 22, "alert": 23, "metric": 24,
}

_TOPIC_PATTERN = re.compile(r"[a-z]+")


def _topic_vector(text: str) -> list[float]:
    """A unit-ish vector from the topics named in ``text``.

    Unknown words contribute nothing, so filler text does not blur the
    geometry; a text naming no known topic lands on a fixed orthogonal axis so
    it is close to nothing.
    """
    weights = [0.0] * DIM
    hits = 0
    for word in _TOPIC_PATTERN.findall(text.lower()):
        slot = TOPICS.get(word)
        if slot is None:
            continue
        weights[slot] += 1.0
        hits += 1
    if hits == 0:
        weights[DIM - 1] = 1.0
    norm = math.sqrt(sum(value * value for value in weights)) or 1.0
    return [value / norm for value in weights]


def semantic_embed(texts: Sequence[str]) -> list[list[float]]:
    return [_topic_vector(text) for text in texts]


def _make_system(path: Path, provider: CallableEmbedding) -> MemorySystem:
    config = MemoryConfig(
        db_path=path,
        l2=L2Config(base_stability_hours=100_000.0, reinforce_on_retrieve=False),
    )
    return MemorySystem(config, embedding=provider)


#: Per-record variation. Every record needs a distinct summary or L2's own
#: dedup merges it into the first one (``summary_hash``), and the fixtures
#: silently collapse to a single row -- which is exactly what happened on the
#: first run of this tool: three "relational evidence" records became one.
#: A nonce word keeps them distinct without adding a recognised topic, so the
#: vector geometry is unaffected.
_NONCE = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
]


def _nonce(index: int) -> str:
    return f"tag{_NONCE[index % len(_NONCE)]}{index}"


def _build_store(memory: MemorySystem, rng: random.Random) -> dict[str, Any]:
    """Seed a store with anchors, bridged relational evidence and duplicates.

    Returns the metadata a caller needs to judge the query afterwards: the
    query text, which record is the anchor it should reach, and which bridged
    record only structure can recover.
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
    # The anchor answers the query directly.
    add(anchor_text, session="s-auth")

    # Relational evidence: shares the anchor's session, says nothing about the
    # query terms, so no similarity ranking can place it near the top.
    bridged: list[str] = []
    bridged_texts: list[str] = []
    for index in range(3):
        text = f"jitter retry cache evict {_nonce(index)}"
        bridged_texts.append(text)
        bridged.append(add(text, session="s-auth"))

    # Near-duplicates of the anchor: similar enough to be suppressed as
    # restatements, distinct enough that L2 keeps them as rows.
    duplicate_texts: list[str] = []
    for index in range(3):
        text = f"{anchor_text} {_nonce(10 + index)}"
        duplicate_texts.append(text)
        add(text, session="s-auth")

    # Unrelated neighbours: they exist so the store is not one blob, and so the
    # candidate pool has something to exclude.
    for index in range(18):
        topics = rng.sample(list(TOPICS), 3)
        add(" ".join(topics) + f" {_nonce(20 + index)}", session=f"s-noise-{index}")

    return {
        "query": anchor_text,
        "anchor": facts[anchor_text],
        "bridged": bridged,
        "duplicates": [facts[text] for text in duplicate_texts],
    }


def _run(memory: MemorySystem, query: str, limit: int, forest: bool) -> dict[str, Any]:
    result = memory.recall(
        query, project_id="bench", k_l2=limit, k_l3=0, forest=forest, legacy_topk=not forest
    )
    report = result.forest
    ids = [hit.episode.memory_id for hit in result.episodes]
    return {
        "returned": len(ids),
        "ids": ids,
        "degraded": result.degraded,
        "verified_edges": None if report is None else report.get("verified_edges"),
        "components": None if report is None else report.get("components"),
        "candidates": None if report is None else report.get("candidates"),
        "selected": None if report is None else report.get("selected"),
        "suppressed": None if report is None else len(report.get("suppressed_redundant") or []),
        "via_anchor": sum(1 for hit in result.episodes if getattr(hit, "via_anchor", None)),
    }


def measure(seeds: int, limit: int) -> dict[str, Any]:
    from memory_system.candidate_graph import build_candidate_graph, seed_pool
    from memory_system.evidence import candidates_from_graph, relations_from_verified, verify_edges
    from memory_system.forest import evaluate

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(seeds):
            rng = random.Random(seed)
            path = Path(tmp) / f"bench-{seed}.db"
            provider = CallableEmbedding(semantic_embed, DIM, identity=f"sem-{seed}")
            memory = _make_system(path, provider)
            try:
                meta = _build_store(memory, rng)
                forest = _run(memory, meta["query"], limit, forest=True)
                legacy = _run(memory, meta["query"], limit, forest=False)
                # The solver's own arithmetic, re-run here so the report can show
                # *why* a structurally-attached record was or was not admitted
                # rather than only that it was not.
                arithmetic = _solver_arithmetic(memory, meta, limit)
            finally:
                memory.close()

            def recovers(run: dict[str, Any]) -> int:
                return len(set(run["ids"]) & set(meta["bridged"]))

            def anchor_kept(run: dict[str, Any]) -> bool:
                return meta["anchor"] in run["ids"]

            rows.append(
                {
                    "seed": seed,
                    "forest": {
                        **forest,
                        "bridged_recovered": recovers(forest),
                        "anchor_kept": anchor_kept(forest),
                    },
                    "legacy": {
                        **legacy,
                        "bridged_recovered": recovers(legacy),
                        "anchor_kept": anchor_kept(legacy),
                    },
                    "arithmetic": arithmetic,
                    # The criteria recorded on 2026-12-02: a forest that is really
                    # doing its job verifies edges, chains several nodes, and
                    # reaches at least one memory through an anchor.
                    "forest_is_structural": bool(
                        forest["verified_edges"]
                        and forest["components"] is not None
                        and forest["components"] < forest["returned"]
                        and forest["via_anchor"] > 0
                    ),
                }
            )
    return {"seeds": seeds, "limit": limit, "rows": rows}


def _solver_arithmetic(
    memory: MemorySystem, meta: dict[str, Any], limit: int
) -> dict[str, Any]:
    """Re-run seed → graph → verify → candidates and score both proposals.

    This is what makes a "the forest did not recover it" result diagnostic
    instead of a bare zero: it reports the per-node utility of the bridged
    records, the gain of each verified edge, and the objective of an
    anchor-only set against the same set with the bridged nodes swapped in.
    """
    from memory_system.candidate_graph import build_candidate_graph, seed_pool
    from memory_system.evidence import candidates_from_graph, relations_from_verified, verify_edges
    from memory_system.forest import evaluate

    fcfg = memory.config.forest
    retriever = memory.retriever
    seeds, truncated = seed_pool(retriever.episodic, meta["query"], ["bench"], cfg=fcfg)
    if not seeds:
        return {"empty": True}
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
    # Materialise: ``relations_from_verified`` may return a generator, and it is
    # consumed twice below (once by ``evaluate``, once for the gain report).
    relations = list(relations_from_verified(verified))
    by_id = {c.id: c for c in candidates}
    kappa, lam = fcfg.kappa, fcfg.lam

    ranked = sorted(candidates, key=lambda c: (-c.utility, c.id))
    seed_ids = [c.id for c in ranked[:limit]]
    anchors_only = evaluate(seed_ids, relations, candidates=by_id, kappa=kappa, lam=lam)

    # Swap the bridged records in for the lowest-utility seeds and re-score.
    spaced = [m for m in seed_ids if m != meta["anchor"]][:-len(meta["bridged"]) or None]
    with_bridged = [meta["anchor"], *spaced, *meta["bridged"]][:limit]
    alternative = evaluate(with_bridged, relations, candidates=by_id, kappa=kappa, lam=lam)

    return {
        "verified_edges": len(verified),
        "bridged_utility": [round(by_id[m].utility, 4) for m in meta["bridged"] if m in by_id],
        "edge_gain": [round(r.gain(kappa, lam), 4) for r in relations],
        "node_penalty": round(kappa, 4),
        "anchors_only_objective": round(anchors_only.objective, 4),
        "with_bridged_objective": round(alternative.objective, 4),
        "bridged_admitted": len(set(alternative.nodes) & set(meta["bridged"])),
    }


def summarise(payload: dict[str, Any]) -> str:
    rows = payload["rows"]
    total = len(rows) or 1

    def mean(key: str, side: str) -> float:
        # The top-K baseline reports no forest at all, so its structural fields
        # are ``None``; averaging ``None`` as zero would read as "measured 0".
        values = [row[side][key] for row in rows if row[side][key] is not None]
        return sum(values) / len(values) if values else float("nan")

    def show(value: float) -> str:
        return "n/a" if value != value else f"{value:.2f}"

    lines = [f"seeds={payload['seeds']} limit={payload['limit']}"]
    lines.append(f"{'':22}{'forest':>10}{'top-K':>10}")
    for key, label in (
        ("returned", "returned"),
        ("bridged_recovered", "relational found"),
        ("anchor_kept", "anchor kept"),
        ("suppressed", "suppressed"),
        ("via_anchor", "via_anchor"),
    ):
        lines.append(f"{label:22}{show(mean(key, 'forest')):>10}{show(mean(key, 'legacy')):>10}")
    structural = sum(row["forest_is_structural"] for row in rows)
    lines.append(f"forest_is_structural  {structural}/{total} seeds")
    improved = sum(
        1
        for row in rows
        if row["forest"]["bridged_recovered"] > row["legacy"]["bridged_recovered"]
    )
    worse = sum(
        1
        for row in rows
        if row["forest"]["bridged_recovered"] < row["legacy"]["bridged_recovered"]
    )
    lines.append(f"relational recall better in {improved}/{total}, worse in {worse}/{total}")

    # Why: the solver's arithmetic, so "not recovered" is auditable.
    arith = [row["arithmetic"] for row in rows if row.get("arithmetic")]
    if arith:
        def amean(key: str) -> float:
            values = [
                value
                for entry in arith
                for value in ([entry[key]] if isinstance(entry.get(key), (int, float)) else entry.get(key, []))
                if isinstance(value, (int, float))
            ]
            return sum(values) / len(values) if values else float("nan")

        lines.append("")
        lines.append("why — solver arithmetic (mean per store):")
        lines.append(f"  verified edges         {amean('verified_edges'):.2f}")
        lines.append(f"  bridged node utility   {amean('bridged_utility'):.4f}")
        lines.append(f"  per-edge gain (B_e)    {amean('edge_gain'):.4f}")
        lines.append(f"  per-node cost (kappa)  {amean('node_penalty'):.4f}")
        lines.append(f"  objective anchors-only {amean('anchors_only_objective'):.4f}")
        lines.append(f"  objective with bridged {amean('with_bridged_objective'):.4f}")
        lines.append(f"  bridged admitted       {amean('bridged_admitted'):.2f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12, help="how many independent stores")
    parser.add_argument("--limit", type=int, default=6, help="k_l2 for the recall")
    parser.add_argument("--json", type=Path, default=None, help="write the full payload here")
    args = parser.parse_args(argv)

    payload = measure(args.seeds, args.limit)
    print(summarise(payload))
    if args.json:
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nfull payload -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())