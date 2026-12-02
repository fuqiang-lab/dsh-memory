"""Does the links layer change what top-K retrieves, under a fair gold?

Usage:
    python tools/measure_link_value.py <path-to-memory.db>

The previous measurement used fact provenance as gold, which is pair-free in this
store (every fact cites exactly one episode), so it could not observe links
either way. This uses the session instead: a memory's *session siblings* are the
set a user would consider "the rest of that work". Then it compares

    point-wise top-K                vs  top-K over the link-expanded candidate pool

i.e. exactly the experiment the paper runs (node-wise vs graph-aware), with a
gold definition that structural links can actually reach.
"""

import sys

sys.path.insert(0, "tools")
from pathlib import Path
from _diag_store import connect_ro, cosine, dice, load_episodes, load_links, trigrams

db = Path(sys.argv[1])
conn = connect_ro(db)
projects = [r[0] for r in conn.execute("select distinct project_id from l2_episodes")]
episodes = load_episodes(conn, projects)
links = load_links(conn, projects)
session = {
    r["memory_id"]: r["session_key"]
    for r in conn.execute("select memory_id, session_key from l2_episodes")
}
conn.close()

by_id = {e.memory_id: e for e in episodes}
adj = {}
for src, dst, _k, _w in links:
    adj.setdefault(src, set()).add(dst)
    adj.setdefault(dst, set()).add(src)

has_vec = sum(1 for e in episodes if e.vector) >= 0.5 * len(episodes)
grams = {e.memory_id: trigrams(e.summary) for e in episodes}


def sim(q, other):
    if has_vec and q.vector and other.vector:
        return cosine(q.vector, other.vector)
    return dice(grams[q.memory_id], grams[other.memory_id])


K = 8
HOP = 2
plain_recall, link_recall = [], []
plain_q = link_q = 0

for q in episodes:
    sibs = {
        m for m, s in session.items() if s and s == session[q.memory_id] and m != q.memory_id
    }
    if not sibs:
        continue
    link_q += 1

    ranked = sorted(
        (e for e in episodes if e.memory_id != q.memory_id), key=lambda e: -sim(q, e)
    )
    plain_top = {e.memory_id for e in ranked[:K]}
    plain_hit = len(sibs & plain_top)
    plain_recall.append(plain_hit / len(sibs))

    # Graph-aware: same ranking, but candidates reachable through links get a
    # structural bonus -- the minimal honest form of the paper's idea, with no
    # model calls.
    reach = set()
    frontier = set(plain_top)
    for _ in range(HOP):
        step = set()
        for m in frontier:
            step |= adj.get(m, set())
        step -= reach
        reach |= step
        frontier = step
    pool = {e.memory_id for e in ranked}
    boosted = sorted(
        pool,
        key=lambda m: -(
            sim(q, by_id[m]) + 0.15 * (1.0 if m in reach else 0.0)
        ),
    )
    link_top = set(boosted[:K])
    link_recall.append(len(sibs & link_top) / len(sibs))

print(f"questions with session siblings: {link_q}")
print(f"gold (session siblings) per question: mean={sum(len([1 for m,s in session.items() if s and s==session[x.memory_id] and m!=x.memory_id]) for x in episodes if session[x.memory_id])/max(link_q,1):.2f}")
print(f"point-wise top-{K} Recall: {100*sum(plain_recall)/max(len(plain_recall),1):.2f}%")
print(f"link-boosted top-{K} Recall: {100*sum(link_recall)/max(len(link_recall),1):.2f}%")
gained = sum(1 for a, b in zip(plain_recall, link_recall) if b > a)
lost = sum(1 for a, b in zip(plain_recall, link_recall) if b < a)
print(f"questions improved: {gained}, worsened: {lost}")