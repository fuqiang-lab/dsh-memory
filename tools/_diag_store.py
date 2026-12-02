"""Shared store access for the evidence-forest diagnostic.

Deliberately separate from ``memory_system``: the measurement must not change
the code it measures, and it must work against the *live* store (read-only,
``mode=ro``) rather than a fixture.

The store's shape that matters here:

* ``l2_episodes.ord`` is the ``rowid`` the vector index (``vec_l2``) and the
  full-text index key on, so a vector maps back to a memory through ``ord``.
* ``l3_edges.meta.episode_ids`` is real provenance: which L2 episodes asserted
  the fact. That is the only gold signal this store has, and it is what the
  diagnostic uses.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from memory_system.vectors import unpack_vector  # noqa: E402


def default_db() -> Path:
    for env, suffix in (("DSH_MEMORY_HOME", "memory.db"), ("DSH_HOME", "memory/memory.db")):
        raw = os.environ.get(env)
        if raw:
            candidate = Path(os.path.expanduser(raw)) / suffix
            if candidate.exists():
                return candidate
    return Path(os.path.expanduser("~/.dsh/memory/memory.db"))


def connect_ro(path: Path) -> sqlite3.Connection:
    """Read-only connection with the ``vec0`` module loaded."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        import sqlite_vec  # type: ignore

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
    except Exception:  # noqa: BLE001 - the plain table below still works
        pass
    return conn


@dataclass(slots=True)
class Episode:
    memory_id: str
    project_id: str
    summary: str
    created_at: str
    ord: int
    vector: list[float] | None = None


@dataclass(slots=True)
class Fact:
    edge_id: str
    head: str
    tail: str
    relation: str
    confidence: float
    episodes: frozenset[str]


def load_episodes(conn: sqlite3.Connection, project_ids: list[str]) -> list[Episode]:
    marks = ",".join("?" for _ in project_ids)
    vectors: dict[int, list[float]] = {}
    try:
        for r in conn.execute("select rowid, embedding from vec_l2"):
            blob = r["embedding"]
            if isinstance(blob, (bytes, bytearray)):
                vectors[int(r["rowid"])] = list(unpack_vector(blob))
            elif isinstance(blob, str):
                vectors[int(r["rowid"])] = json.loads(blob)
            else:
                vectors[int(r["rowid"])] = list(blob)
    except sqlite3.Error:
        pass

    out = []
    for r in conn.execute(
        f"select ord, memory_id, project_id, summary, created_at from l2_episodes "
        f"where project_id in ({marks}) and summary is not null and summary != ''",
        project_ids,
    ):
        out.append(
            Episode(
                memory_id=r["memory_id"],
                project_id=r["project_id"],
                summary=r["summary"],
                created_at=r["created_at"],
                ord=int(r["ord"] or 0),
                vector=vectors.get(int(r["ord"] or 0)),
            )
        )
    return out


def load_facts(conn: sqlite3.Connection, project_ids: list[str]) -> list[Fact]:
    marks = ",".join("?" for _ in project_ids)
    out = []
    for r in conn.execute(
        f"select edge_id, head_id, tail_id, relation, confidence, meta from l3_edges "
        f"where project_id in ({marks})",
        project_ids,
    ):
        meta = json.loads(r["meta"]) if r["meta"] else {}
        out.append(
            Fact(
                edge_id=r["edge_id"],
                head=r["head_id"],
                tail=r["tail_id"],
                relation=r["relation"],
                confidence=float(r["confidence"] or 0.0),
                episodes=frozenset(meta.get("episode_ids") or ()),
            )
        )
    return out


def load_links(conn: sqlite3.Connection, project_ids: list[str]) -> list[tuple[str, str, str, float]]:
    """``(src, dst, kind, weight)`` for every structural memory-to-memory link."""
    marks = ",".join("?" for _ in project_ids)
    try:
        rows = conn.execute(
            f"select src_id, dst_id, kind, weight from l2_links where project_id in ({marks})",
            project_ids,
        ).fetchall()
    except sqlite3.Error:
        return []  # store predates the links layer
    return [(r["src_id"], r["dst_id"], r["kind"], float(r["weight"] or 0.0)) for r in rows]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def trigrams(text: str) -> set[str]:
    flat = "".join(ch for ch in text.lower() if ch.isalnum())
    if len(flat) < 3:
        return {flat} if flat else set()
    return {flat[i : i + 3] for i in range(len(flat) - 2)}


def dice(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))