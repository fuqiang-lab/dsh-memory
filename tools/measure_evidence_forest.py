"""Read-only diagnostic: is "query-aware evidence forest" worth building here?

Reproduces the accessibility partition of GraphMemix (arXiv:2608.26983, Table 4)
on a *real* dsh-memory store, then asks the question that decides the design:
**does point-wise top-K lose gold evidence that is reachable in the candidate
graph?**

Gold proxy (this store has no benchmark annotations): ``l3_edges.meta
.episode_ids`` records which L2 episodes asserted a fact. A query derived from
such an episode should retrieve that episode -- it *is* the evidence. So

    gold(q) = {q's episode} ∪ {episodes sharing a fact with it}

Three buckets, mirroring the paper:

    Direct       gold present in the point-wise top-K
    Recoverable  gold absent from top-K but reachable in the bounded candidate
                 graph (seeds + <= H hops of fact expansion) -- the paper's upside
    NoAccess     reachable by neither

The deciding number is ``pct_recoverable``. The paper's premise is that it is
large (15-39%); on a near-disconnected graph it is ~0 and a forest optimizer has
nothing to compose.

Read-only (``mode=ro``); never writes to the store.

Usage:
    python tools/measure_evidence_forest.py
    python tools/measure_evidence_forest.py --all-projects --k 8 --hops 2
    python tools/measure_evidence_forest.py --project fuqiang-lab-dsh-memory --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diag_store import (  # noqa: E402
    Episode,
    Fact,
    connect_ro,
    cosine,
    default_db,
    dice,
    load_episodes,
    load_facts,
    load_links,
    trigrams,
)


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def graph_stats(episodes: list[Episode], facts: list[Fact]) -> dict:
    """Degree distribution over episodes -- the premise a forest needs."""
    incidental: dict[str, int] = {e.memory_id: 0 for e in episodes}
    for fact in facts:
        for ep in fact.episodes:
            if ep in incidental:
                incidental[ep] += 1
    degrees = [d for d in incidental.values()]
    non_isolated = [d for d in degrees if d > 0]
    return {
        "episodes": len(episodes),
        "facts": len(facts),
        "facts_per_episode_mean": round(statistics.mean(degrees), 3) if degrees else 0.0,
        "episodes_with_no_fact": sum(1 for d in degrees if d == 0),
        "pct_episodes_isolated": pct(sum(1 for d in degrees if d == 0), len(degrees)),
        "degree_max": max(degrees) if degrees else 0,
        "non_isolated_mean": round(statistics.mean(non_isolated), 3) if non_isolated else 0.0,
        # How many episodes a fact's provenance reaches: a fact grouping n
        # episodes is an n-way link the forest could use.
        "provenance_group_mean": round(
            statistics.mean([len(f.episodes) for f in facts]), 3
        )
        if facts
        else 0.0,
    }


def run(
    *,
    db: Path,
    project_ids: list[str],
    k: int,
    hops: int,
    limit: int | None,
) -> dict:
    conn = connect_ro(db)
    episodes = load_episodes(conn, project_ids)
    facts = load_facts(conn, project_ids)
    links = load_links(conn, project_ids)
    conn.close()

    by_id = {e.memory_id: e for e in episodes}
    ep_facts: dict[str, list[Fact]] = {}
    for fact in facts:
        for ep in fact.episodes:
            ep_facts.setdefault(ep, []).append(fact)

    # Structural adjacency from ``l2_links``: this is the edge set the forest
    # would actually have to work with, and it is independent of whether a fact
    # triple happens to exist.
    link_adj: dict[str, list[str]] = {}
    for src, dst, _kind, _weight in links:
        link_adj.setdefault(src, []).append(dst)
        link_adj.setdefault(dst, []).append(src)

    def expand(nodes: set[str]) -> set[str]:
        """One hop through structural links *and* shared facts."""
        step: set[str] = set()
        for ep in nodes:
            step.update(link_adj.get(ep, ()))
            for fact in ep_facts.get(ep, ()):
                step |= fact.episodes
        return step

    # A question is an episode that some fact cites -- those are the only
    # episodes with a defensible ground truth here.
    questions = [ep for ep in episodes if ep.memory_id in ep_facts and ep.vector]
    if limit:
        questions = questions[:limit]

    gram_cache = {e.memory_id: trigrams(e.summary) for e in episodes}
    has_vectors = sum(1 for e in episodes if e.vector) >= 0.5 * max(len(episodes), 1)

    def score(q: Episode, other: Episode) -> float:
        if has_vectors and q.vector and other.vector:
            return cosine(q.vector, other.vector)
        return dice(gram_cache[q.memory_id], gram_cache[other.memory_id])

    buckets = {"direct": 0, "recoverable": 0, "no_access": 0}
    gold_total = 0
    gold_in_topk = 0
    narrowed = 0  # candidate pool smaller than the whole store
    structural_questions = 0
    structural_hit = 0
    link_reach = 0
    link_recovered = 0

    for q in questions:
        gold = {q.memory_id} | {ep for f in ep_facts[q.memory_id] for ep in f.episodes}
        gold &= set(by_id)

        # The query episode *is* in the corpus: a self-query must be able to
        # retrieve itself, otherwise every question looks "missed" for a reason
        # that has nothing to do with the selector (this measured 0% direct
        # until the exclusion was removed).
        ranked = [e for e in episodes if e.memory_id != q.memory_id]
        ranked.sort(key=lambda e: -score(q, e))
        topk = {e.memory_id for e in ranked[: k - 1]} | {q.memory_id}

        # Structural credit is only meaningful when another memory is the point:
        # with one-episode provenance, gold == the query itself and "did top-K
        # retrieve the query" is a tautology, not evidence about the selector.
        multi_episode = {g for g in gold if g != q.memory_id}
        if multi_episode:
            structural_questions += 1
            if multi_episode & topk:
                structural_hit += 1

        # Bounded candidate graph: seeds are top-K episodes *and* every episode
        # the query's own facts cite (the "anchor" the paper expands from).
        reachable = set(topk) | gold
        frontier = set(reachable)
        for _ in range(hops):
            step = expand(frontier) - reachable
            if not step:
                break
            reachable |= step
            frontier = step
        pool = sorted(reachable, key=lambda mid: -score(q, by_id[mid]))
        candidate_topk = set(pool[: max(k * 6, k)])
        if reachable != set(by_id):
            narrowed += 1

        # What the *links* alone contributed to reachability: the number that
        # decides whether the links layer was worth building. Only links count
        # here -- fact provenance is excluded, so this cannot flatter itself.
        reachable_links = set(topk)
        frontier = set(topk)
        for _ in range(hops):
            step: set[str] = set()
            for ep in frontier:
                step.update(link_adj.get(ep, ()))
            step -= reachable_links
            if not step:
                break
            reachable_links |= step
            frontier = step
        link_reach += len(reachable_links - topk)
        if gold & (reachable_links - topk):
            link_recovered += 1

        gold_total += len(gold)
        gold_in_topk += len(gold & topk)
        if gold & topk:
            buckets["direct"] += 1
        elif gold & candidate_topk:
            buckets["recoverable"] += 1
        else:
            buckets["no_access"] += 1

    n = len(questions)
    return {
        "db": str(db),
        "projects": project_ids,
        "graph": graph_stats(episodes, facts),
        "scoring": "cosine(l2 vectors)" if has_vectors else "trigram dice (no vectors)",
        "questions": n,
        "k": k,
        "hops": hops,
        "bounded_pool_used_for_pct": pct(narrowed, n),
        "direct": buckets["direct"],
        "recoverable": buckets["recoverable"],
        "no_access": buckets["no_access"],
        "pct_direct": pct(buckets["direct"], n),
        "pct_recoverable": pct(buckets["recoverable"], n),
        "pct_no_access": pct(buckets["no_access"], n),
        "gold_recall_topk": round(gold_in_topk / gold_total, 4) if gold_total else None,
        "gold_total": gold_total,
        # The only column that can justify a forest: questions whose answer
        # needs a memory *other than the query itself*. Zero here means this
        # store cannot test the idea at all, and the 100% Direct above is an
        # artifact of single-episode provenance, not a passing grade.
        "structural_questions": structural_questions,
        "structural_hit": structural_hit,
        "pct_structural_recall": pct(structural_hit, structural_questions),
        # Reachability the structural links added beyond top-K, and how often
        # that reachability contained gold. Zero links means the store predates
        # the layer (or the backfill was not run).
        "links": len(links),
        "mean_link_reach_per_question": round(link_reach / n, 2) if n else 0.0,
        "questions_with_gold_via_links": link_recovered,
        "pct_gold_via_links": pct(link_recovered, n),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--all-projects", action="store_true")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    db = args.db or default_db()
    if not db.exists():
        print(f"no store at {db}", file=sys.stderr)
        return 2

    conn = connect_ro(db)
    if args.project:
        project_ids = [args.project]
    elif args.all_projects:
        project_ids = [r[0] for r in conn.execute("select distinct project_id from l2_episodes")]
    else:
        row = conn.execute(
            "select project_id from l2_episodes group by project_id order by count(*) desc limit 1"
        ).fetchone()
        project_ids = [row[0]] if row else []
    conn.close()

    report = run(project_ids=project_ids, k=args.k, hops=args.hops, limit=args.limit, db=db)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())