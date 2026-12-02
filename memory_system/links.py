"""Memory-to-memory links: the "schema edges" of GraphMemix §3.3.

Why this exists
---------------
Facts in ``l3_edges`` connect *entities*, and a memory only enters that graph
when the model happened to supply an explicit fact triple. Measured on the live
store before this module existed: 1210 memories, 335 facts, **86.2% of memories
had no link at all**, and every one of the 335 facts cited *exactly one*
episode. Consequence: no question could be answered by combining memories, so
query-aware evidence selection had nothing to select.

The paper's own structure is mostly *schema* relations -- same session, adjacent
turn -- not inferred semantics (arXiv:2608.26983 §3.3, A.1). Those are all
derivable from columns the store already has, so this module builds exactly
those and nothing else:

    same_session  two memories sharing a ``session_key`` (the paper's same_round)
    consecutive   two memories written back to back (the paper's consecutive_turn)

Two deliberate refusals
-----------------------
**No "same project" links.** Every memory in a project shares that, so it would
connect the whole store into one component and destroy the distinction a forest
depends on. Density without discrimination is worse than sparseness.

**No inference.** A link records a *structural* fact about provenance, not a
claim about the world. Nothing here reads summary text, so a link cannot be
wrong in the way an extracted triple can be wrong. For the same reason links do
not live in ``l3_edges``: that table's rows carry confidence, validity and
conflict policy, and a "these came from one session" row would compete with real
facts during recall.

Links are undirected. ``src_id < dst_id`` is enforced (not assumed) by
:func:`_ordered`, so one pair has exactly one row and the two readings cannot
drift apart.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .storage import Store, to_iso, utcnow

KIND_SAME_SESSION = "same_session"
KIND_CONSECUTIVE = "consecutive"

#: Structural reliability ceilings, mirroring ``w_schema`` in the paper (§3.4):
#: sharing a session is a stronger statement than being written next to
#: something, so a consecutive link must not outrank a session link even before
#: any query-conditioned verification.
WEIGHTS = {
    KIND_SAME_SESSION: 0.9,
    KIND_CONSECUTIVE: 0.5,
}

#: Same-session links are emitted for groups up to this size; beyond it the
#: group is a bulk import (a whole session ingested at once), and connecting it
#: completely would produce O(n^2) rows that all say the same thing. For larger
#: groups only the consecutive chain is kept, which is what a real session
#: looks like anyway.
MAX_SESSION_GROUP = 24


@dataclass(slots=True)
class Link:
    link_id: str
    project_id: str
    src_id: str
    dst_id: str
    kind: str
    weight: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_id": self.link_id,
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "kind": self.kind,
            "weight": round(self.weight, 4),
        }


def new_link_id() -> str:
    return "lk_" + uuid.uuid4().hex[:16]


def _ordered(a: str, b: str) -> tuple[str, str]:
    """Canonical direction, so one pair has one row (the index is on the pair)."""
    return (a, b) if a <= b else (b, a)


class EpisodeLinker:
    """Writes and reads ``l2_links``.

    Kept separate from :class:`~memory_system.l2.EpisodicMemory` because it
    answers a different question ("what is this memory next to?") from the one
    L2 answers ("what is this memory?"), and because the backfill needs it
    without touching episode rows.
    """

    def __init__(self, store: Store) -> None:
        self.store = store

    # ── writes ──────────────────────────────────────────────────────────
    def link_pair(self, project_id: str, a: str, b: str, kind: str) -> bool:
        """Ensure the link between two memories is at least ``kind``.

        Returns True when a row was created *or upgraded*. A pair is connected
        for the strongest reason available (``same_session`` outranks
        ``consecutive``), so calling this twice is a no-op and calling it with a
        stronger kind later upgrades rather than duplicates.
        """
        if not a or not b or a == b:
            return False
        src, dst = _ordered(a, b)
        weight = WEIGHTS.get(kind, 0.5)
        # A pair holds one link, and its kind must be the *strongest* reason the
        # pair is connected -- not whichever rule happened to run first. Both
        # rules fire for the same two memories (a session's members are usually
        # also written back to back), so "first writer wins" made the kind depend
        # on evaluation order: the consecutive link created first silently
        # suppressed the same_session link, and links_added reported 0.
        existing = self.store.query_one(
            "SELECT kind, weight FROM l2_links WHERE src_id = ? AND dst_id = ?", (src, dst)
        )
        if existing is not None:
            if weight <= float(existing["weight"] or 0.0):
                return False
            self.store.execute(
                "UPDATE l2_links SET kind = ?, weight = ? WHERE src_id = ? AND dst_id = ?",
                (kind, weight, src, dst),
            )
            return True
        # ``rowcount`` is unusable with ``INSERT OR IGNORE``: SQLite reports 0 for
        # an insert that did happen, which is how every session link came back as
        # "not added". Existence is checked above instead, inside the caller's
        # transaction, so it is not a race.
        self.store.execute(
            """INSERT OR IGNORE INTO l2_links
                   (link_id, project_id, src_id, dst_id, kind, weight, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (new_link_id(), project_id, src, dst, kind, weight, to_iso(utcnow())),
        )
        return True

    def link_after_write(
        self,
        *,
        project_id: str,
        memory_id: str,
        session_key: str | None,
        created_at: str,
    ) -> int:
        """Connect a just-written memory to its structural neighbours.

        Two rules, both from data the row already carries:

        * **consecutive** -- the previous memory in this project (by ``ord``);
          a session usually unfolds as a chain, and this is the link that stays
          meaningful even when ``session_key`` is absent (the plugin does not
          always pass one).
        * **same_session** -- every other memory in the same session.

        Called inside the caller's transaction so a link never outlives a
        rolled-back episode.
        """
        if not memory_id:
            return 0
        added = 0
        previous = self.store.query_one(
            "SELECT memory_id FROM l2_episodes WHERE project_id = ? AND memory_id != ? "
            "ORDER BY ord DESC LIMIT 1",
            (project_id, memory_id),
        )
        if previous is not None:
            added += self.link_pair(project_id, previous["memory_id"], memory_id, KIND_CONSECUTIVE)
        if session_key:
            siblings = [
                row["memory_id"]
                for row in self.store.query(
                    "SELECT memory_id FROM l2_episodes "
                    "WHERE project_id = ? AND session_key = ? AND memory_id != ? "
                    "ORDER BY ord DESC LIMIT ?",
                    (project_id, session_key, memory_id, MAX_SESSION_GROUP),
                )
            ]
            # The cap applies to the *group*, not to one write's view of it. A
            # LIMIT here bounds how many siblings one write links to, which is a
            # different thing: a 27-memory "session" kept adding links on every
            # write and reached 348 rows (verified), i.e. an O(n^2) import. Once
            # the group is too large the chain from ``consecutive`` is the only
            # structure it gets, which is what a bulk load needs anyway.
            group_size = len(siblings) + 1
            if group_size <= MAX_SESSION_GROUP:
                for sibling in siblings:
                    added += self.link_pair(project_id, sibling, memory_id, KIND_SAME_SESSION)
        return added

    def backfill(self, *, project_id: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """Add the links an existing store never had.

        Additive only: it inserts links and never updates or deletes an episode
        or a fact, so it can be re-run and can be undone by dropping the rows
        whose ``kind`` it wrote.
        """
        where = "WHERE project_id = ?" if project_id else ""
        params: tuple[Any, ...] = (project_id,) if project_id else ()

        before = self.store.scalar("SELECT count(*) FROM l2_links", (), default=0) or 0

        # consecutive: every memory to its predecessor in the same project
        rows = self.store.query(
            f"""SELECT memory_id, project_id, created_at, session_key,
                       LAG(memory_id) OVER (PARTITION BY project_id ORDER BY ord) AS prev_id
                  FROM l2_episodes {where} ORDER BY project_id, ord""",
            params,
        )
        consecutive = 0
        for row in rows:
            if row["prev_id"]:
                if self.link_pair(row["project_id"], row["prev_id"], row["memory_id"], KIND_CONSECUTIVE):
                    consecutive += 1

        # same_session: complete linkage inside each bounded session group
        groups = self.store.query(
            f"""SELECT project_id, session_key, group_concat(memory_id, char(31)) AS ids, count(*) AS n
                  FROM l2_episodes {where} {"AND" if where else "WHERE"} session_key IS NOT NULL
                 GROUP BY project_id, session_key
                HAVING n > 1 ORDER BY n DESC""",
            params,
        )
        session = 0
        for group in groups:
            if int(group["n"]) > MAX_SESSION_GROUP:
                continue  # a bulk import, not a session; the chain above covers it
            ids = str(group["ids"]).split("\x1f")
            for i, a in enumerate(ids):
                for b in ids[i + 1 :]:
                    if self.link_pair(group["project_id"], a, b, KIND_SAME_SESSION):
                        session += 1

        after = self.store.scalar("SELECT count(*) FROM l2_links", (), default=0) or 0
        return {
            "project_id": project_id,
            "links_before": int(before),
            "links_after": int(after),
            "added": int(after) - int(before),
            "consecutive_added": consecutive,
            "same_session_added": session,
        }

    # ── reads ───────────────────────────────────────────────────────────
    def links_of(self, memory_id: str, *, kinds: Sequence[str] | None = None) -> list[Link]:
        """Every link touching one memory, either direction."""
        sql = "SELECT * FROM l2_links WHERE (src_id = ? OR dst_id = ?)"
        params: list[Any] = [memory_id, memory_id]
        if kinds:
            sql += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            params.extend(kinds)
        return [self._from_row(r) for r in self.store.query(sql, params)]

    def neighbours(self, memory_ids: Iterable[str], *, limit: int = 64) -> dict[str, list[Link]]:
        """Adjacency for a whole frontier in one query, not one query per node.

        The candidate-graph expansion is the hot path this exists for; a per-id
        lookup would turn a breadth-first step into N round trips.
        """
        ids = [m for m in dict.fromkeys(memory_ids) if m]
        if not ids:
            return {}
        out: dict[str, list[Link]] = {m: [] for m in ids}
        chunk = 400
        for start in range(0, len(ids), chunk):
            part = ids[start : start + chunk]
            marks = ",".join("?" for _ in part)
            rows = self.store.query(
                f"SELECT * FROM l2_links WHERE src_id IN ({marks}) OR dst_id IN ({marks})",
                [*part, *part],
            )
            for row in rows:
                link = self._from_row(row)
                if link.src_id in out:
                    out[link.src_id].append(link)
                if link.dst_id in out and link.dst_id != link.src_id:
                    out[link.dst_id].append(link)
        return out

    def stats(self, project_id: str | None = None) -> dict[str, Any]:
        where = "WHERE project_id = ?" if project_id else ""
        params: tuple[Any, ...] = (project_id,) if project_id else ()
        rows = self.store.query(
            f"SELECT kind, count(*) AS n FROM l2_links {where} GROUP BY kind", params
        )
        by_kind = {r["kind"]: int(r["n"]) for r in rows}
        total = sum(by_kind.values())

        # How much of the corpus this actually touches -- the number the
        # diagnostic cares about, so report it next to the raw counts.
        linked = self.store.scalar(
            f"""SELECT count(DISTINCT m) FROM (
                    SELECT src_id AS m FROM l2_links {where}
                    UNION SELECT dst_id FROM l2_links {where}
                )""",
            (*params, *params) if params else (),
            default=0,
        ) or 0
        episodes = self.store.scalar(
            f"SELECT count(*) FROM l2_episodes {where}", params, default=0
        ) or 0
        return {
            "links": total,
            "by_kind": by_kind,
            "memories_linked": int(linked),
            "memories_total": int(episodes),
            "pct_memories_isolated": (
                round(100.0 * (int(episodes) - int(linked)) / int(episodes), 2) if episodes else 0.0
            ),
        }

    def _from_row(self, row: Any) -> Link:
        return Link(
            link_id=row["link_id"],
            project_id=row["project_id"],
            src_id=row["src_id"],
            dst_id=row["dst_id"],
            kind=row["kind"],
            weight=float(row["weight"] or 0.0),
            created_at=row["created_at"],
        )