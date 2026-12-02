"""The memory system facade.

`MemorySystem` is the only class a host integration needs to know about. It
owns the store, wires the layers together, and exposes use-case-level methods.
The thin DSH adapter (``memory_system.adapters.dsh``) translates tool calls into
these methods; a different Agent runtime writes its own adapter against the
same methods (see DESIGN.md §Portability).

Layering note: L2 <-> L3 is a genuine cycle at the *behaviour* level (L3 edges
cite L2 episodes as evidence; L2 episodes are written with L3 context), but not
at the construction level — :class:`EpisodicMemory` and :class:`SemanticMemory`
are created independently and cross-linked afterwards. Keeping them
independently constructible is what makes them testable in isolation.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from .anchors import Anchor, AnchorRegistry
from .cache import EmbeddingCache
from . import forgetting
from .config import L2Config, L3Config, L4Config, MemoryConfig
from .embedding import EmbeddingProvider, ProbeResult, build_checked_provider, build_provider
from .errors import MemoryError, NotFoundError, ValidationError
from .l2 import Episode, EpisodeHit, EpisodicMemory
from .l3 import Edge, EdgeDecision, Entity, FactInput, SemanticMemory
from .links import EpisodeLinker
from .l4 import SkillDefinition
from .maintenance import Maintenance, TaskReport
from .retrieval import Retriever, SearchOptions, SearchResult
from .storage import Store, json_loads, to_iso, utcnow
from .text import prewarm


@dataclass(slots=True)
class ProjectInfo:
    project_id: str
    display_name: str | None = None
    org_id: str | None = None
    root_path: str | None = None
    created_at: str = ""
    last_seen_at: str = ""


class MemorySystem:
    """One instance per database. Thread-safe (delegates to :class:`Store`)."""

    def __init__(
        self,
        config: MemoryConfig | None = None,
        *,
        embedding: EmbeddingProvider | None = None,
        store: Store | None = None,
    ) -> None:
        self.config = config or MemoryConfig()
        if embedding is not None:
            provider, probe = embedding, ProbeResult(ok=True, provider=embedding.name, dim=embedding.dim)
        else:
            provider, probe = build_checked_provider(self.config.embedding)
        self.probe = probe
        target_dim = provider.dim
        if self.config.embedding.dim != target_dim:
            # The probe may have degraded us to the 256-dim hash backend; the
            # vector index is sized from config, so it must be corrected before
            # the store opens or every write would fail on a width mismatch.
            self.config = self.config.with_(
                embedding=dataclasses.replace(self.config.embedding, dim=target_dim)
            )
        self.store = store or Store(self.config)
        if probe.degraded:
            # Refuse to mix vector spaces on a database that already has rows:
            # down-weighting is reversible, a corrupted similarity space is not.
            if self._store_has_vectors():
                raise MemoryError(
                    "embedding endpoint unavailable and the database already contains vectors; "
                    "refusing to degrade to hash embeddings (would mix incomparable spaces). "
                    f"Cause: {probe.error}"
                )
        if provider.dim != self.store.vectors.dim:
            hint = ""
            if self.config.embedding.preset or self.config.embedding.provider == "http":
                hint = " — the configured model's dimension must match the database"
            raise MemoryError(
                f"embedding dim {provider.dim} != database dim {self.store.vectors.dim}; "
                "switching embedding models requires re-embedding every row" + hint
            )
        self.embeddings = EmbeddingCache(provider)
        # The fingerprint is the claim "every stored vector lives in this
        # provider's space" (needs_reembed consumes it). Stamping it on *any*
        # open would let a same-dim different-model open silently re-claim a
        # mixed space and permanently silence that check — the dim check
        # above already refuses width changes, so only this hole remained.
        stored_fingerprint = self.store.get_meta("embedding_fingerprint")
        if stored_fingerprint != provider.fingerprint:
            if stored_fingerprint and self._store_has_vectors():
                raise MemoryError(
                    f"database vectors were made by embedding '{stored_fingerprint}'; opening with "
                    f"'{provider.fingerprint}' would mix incomparable spaces. Call change_embedding() "
                    "to re-embed every row, or open with the model the database was built with."
                )
            self.store.set_meta("embedding_fingerprint", provider.fingerprint)
        # Move first-call costs (CJK segmenter dictionary) to open time.
        self.tokenizer_ready = prewarm(self.config.lexical.tokenizer)

        # A stored forgetting speed wins over the code default, and has to be
        # applied *before* the layers are built: each holds its own reference to
        # ``config.l2``, so patching afterwards would leave EpisodicMemory and
        # Maintenance on the old constant.
        self.forgetting = forgetting.read_days(self.store)
        if self.forgetting.days * forgetting.HOURS_PER_DAY != self.config.l2.base_stability_hours:
            self.config = forgetting.apply(self.config, self.forgetting.days)

        self.anchors = AnchorRegistry(self.store)
        self.l2 = EpisodicMemory(self.store, self.config, self.embeddings, embedding_cache=self.embeddings)
        self.links = EpisodeLinker(self.store)
        self.l3 = SemanticMemory(
            self.store, self.config, self.embeddings, embedding_cache=self.embeddings, episodic=self.l2
        )
        self.retriever = Retriever(
            self.store, self.config, self.embeddings, episodic=self.l2, semantic=self.l3,
            embedding_cache=self.embeddings, links=self.links,
        )
        self.maintenance = Maintenance(
            self.store,
            self.config,
            episodic=self.l2,
        )

    # ══ lifecycle ═══════════════════════════════════════════════════════
    def _store_has_vectors(self) -> bool:
        """True if any layer already holds embeddings."""
        for kind in ("l2", "l3_entity"):
            try:
                if self.store.vectors.count(kind):
                    return True
            except Exception:  # noqa: BLE001 - absent table means empty
                continue
        return False

    def close(self) -> None:
        self.store.close()

    def change_embedding(
        self,
        provider: EmbeddingProvider,
        *,
        allow_redimension: bool = False,
    ) -> dict[str, Any]:
        """Switch this database to a different embedding model, in place.

        Every stored vector is recomputed so the whole corpus lives in one
        vector space. Refuses a dimension change unless ``allow_redimension``
        is set, because the vector index is fixed-width on disk.

        Only L2 episodes and L3 entities carry vectors: the skill layers that
        used to be embedded alongside them are files now, so they need no
        rebuild.
        """
        previous_fingerprint = self.store.get_meta("embedding_fingerprint")
        previous_dim = self.embeddings.dim
        errors: list[str] = []
        reembedded: dict[str, int] = {}

        if previous_dim != provider.dim and not allow_redimension:
            raise ValidationError(
                f"new provider is {provider.dim}-dim but the store is {previous_dim}-dim; "
                "pass allow_redimension=True to rebuild the vector tables (existing "
                "vectors are dropped, the source text is re-embedded)"
            )

        # The cache is swapped before re-embedding so every write below lands in
        # the new space.
        self.embeddings = EmbeddingCache(provider)
        for owner in (self.l2, self.l3, self.retriever):
            for name in ("embeddings", "_cache"):
                setattr(owner, name, self.embeddings)

        if provider.dim != previous_dim:
            # vec0 tables are fixed-width: recreate rather than migrate.
            self.store.vectors.reset(dim=provider.dim)

        for kind, rows, text_of in (
            ("l2", self.store.query("SELECT ord, summary FROM l2_episodes"), lambda r: r["summary"]),
            (
                "l3_entity",
                self.store.query("SELECT ord, name, type, aliases FROM l3_entities"),
                self._entity_text,
            ),
        ):
            done = 0
            for row in rows:
                try:
                    vector = provider.embed([text_of(row)])[0]
                    self.store.vectors.upsert(kind, int(row["ord"]), vector)
                    done += 1
                except Exception as exc:  # noqa: BLE001 - one bad row must not abort
                    errors.append(f"{kind}: {type(exc).__name__}: {exc}")
            reembedded[kind] = done

        if not errors:
            self.store.set_meta("embedding_fingerprint", provider.fingerprint)
        self.probe = ProbeResult(ok=True, provider=provider.name, dim=provider.dim)
        payload: dict[str, Any] = {
            "previous_fingerprint": previous_fingerprint,
            "new_fingerprint": provider.fingerprint,
            "previous_dim": previous_dim,
            "new_dim": provider.dim,
            "reembedded": reembedded,
            "redimensioned": provider.dim != previous_dim,
            "errors": errors,
        }
        if errors:
            # The fingerprint stays unclaimed on disk (`needs_reembed()` keeps
            # returning True), so a rerun actually finishes the rebuild.
            payload["warning"] = "some layers failed to re-embed; run again to finish"
        return payload

    def _entity_text(self, row: Any) -> str:
        """The text an L3 entity vector is built from (mirrors ``SemanticMemory``)."""
        aliases = json_loads(row["aliases"], []) or []
        return self.l3._entity_text(row["name"], row["type"], aliases)

    def needs_reembed(self) -> bool:
        """Whether stored vectors were made by a different model than this one.

        The fingerprint is claimed only after a *complete* rebuild
        (:meth:`change_embedding` with no errors), so a partial re-embed keeps
        returning True — the honest signal "this space is still mixed", rather
        than a claim that would silently hide it forever.
        """
        stored = self.store.get_meta("embedding_fingerprint")
        return bool(stored) and stored != self.embeddings.fingerprint

    def __enter__(self) -> "MemorySystem":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @classmethod
    def open(cls, home: Path | str, **config_overrides: Any) -> "MemorySystem":
        return cls(MemoryConfig.for_home(home, **config_overrides))

    # ══ projects ════════════════════════════════════════════════════════
    def ensure_project(
        self,
        project_id: str,
        *,
        display_name: str | None = None,
        org_id: str | None = None,
        root_path: str | None = None,
    ) -> ProjectInfo:
        """Idempotently register a project and refresh ``last_seen_at``."""
        if not project_id:
            raise ValidationError("project_id is required")
        now = to_iso(utcnow())
        with self.store.transaction():
            self.store.execute(
                """INSERT INTO projects(project_id, display_name, org_id, root_path, created_at, last_seen_at, stats)
                   VALUES (?,?,?,?,?,?,'{}')
                   ON CONFLICT(project_id) DO UPDATE SET
                     display_name = COALESCE(excluded.display_name, projects.display_name),
                     org_id = COALESCE(excluded.org_id, projects.org_id),
                     root_path = COALESCE(excluded.root_path, projects.root_path),
                     last_seen_at = excluded.last_seen_at""",
                (project_id, display_name, org_id, root_path, now, now),
            )
        return self.get_project(project_id)

    def get_project(self, project_id: str) -> ProjectInfo:
        row = self.store.query_one("SELECT * FROM projects WHERE project_id = ?", (project_id,))
        if row is None:
            raise NotFoundError(f"project {project_id} not found")
        return ProjectInfo(
            project_id=row["project_id"],
            display_name=row["display_name"],
            org_id=row["org_id"],
            root_path=row["root_path"],
            created_at=row["created_at"],
            last_seen_at=row["last_seen_at"],
        )

    def list_projects(self) -> list[ProjectInfo]:
        return [
            ProjectInfo(
                project_id=r["project_id"],
                display_name=r["display_name"],
                org_id=r["org_id"],
                root_path=r["root_path"],
                created_at=r["created_at"],
                last_seen_at=r["last_seen_at"],
            )
            for r in self.store.query("SELECT * FROM projects ORDER BY last_seen_at DESC")
        ]

    # ══ write: one thing happened ═══════════════════════════════════════
    def remember(
        self,
        *,
        project_id: str,
        summary: str,
        importance: float | None = None,
        event_type: str | None = None,
        participants: Sequence[str] | None = None,
        outcome: str | None = None,
        anchor: Anchor | str | None = None,
        session_key: str | None = None,
        content_key: str | None = None,
        meta: dict[str, Any] | None = None,
        facts: Sequence[FactInput | dict[str, Any]] | None = None,
        report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The single high-level write used by both agents and humans.

        One call = one episode + zero or more graph facts that cite it. Doing
        both together is what makes provenance complete: the graph never holds
        a claim without an L2 episode behind it.

        ``report`` is an out-parameter, not part of the return value: callers
        that need to know whether the row was new (a retry of the same
        observation must not be counted as a write) pass a dict and read
        ``report["reused"]`` afterwards. Keeping it out of the return type
        leaves every existing caller untouched.
        """
        self.ensure_project(project_id)
        anchor_id = anchor.anchor_id if isinstance(anchor, Anchor) else anchor
        if anchor_id is None and session_key:
            latest = self.anchors.latest(session_key)
            anchor_id = latest.anchor_id if latest else None
        before = self.l2.find_duplicate(project_id, summary, content_key) if report is not None else None
        # The episode and every fact it justifies commit together or not at
        # all (DESIGN §2): a provider failure on fact k must not leave an
        # episode whose remaining citations were lost. Inner transactions in
        # L2/L3 fold into savepoints here, so this is one atomic write.
        with self.store.transaction():
            episode = self.l2.add(
                project_id=project_id,
                summary=summary,
                importance=importance,
                event_type=event_type,
                participants=participants,
                outcome=outcome,
                session_key=session_key,
                anchor_id=anchor_id,
                content_key=content_key,
                meta=meta,
            )
            decisions: list[dict[str, Any]] = []
            for raw in facts or []:
                fact = raw if isinstance(raw, FactInput) else FactInput(**raw)
                if not fact.episode_ids:
                    fact.episode_ids = [episode.memory_id]
                decision = self.l3.add_fact(project_id, fact)
                decisions.append(
                    {
                        "status": decision.status,
                        "reason": decision.reason,
                        "edge_id": decision.edge.edge_id if decision.edge else None,
                        "conflict": decision.conflict,
                    }
                )
            # Structural links go last, inside the same transaction: a memory with no
            # fact triple would otherwise stay isolated forever, which is how 86%
            # of a 1210-memory store ended up with no structure at all.
            #
            # The count is deliberately *not* added to the return value: ``remember``'s
            # shape is a pinned contract (test_bridge.py::test_remember_report_is_opt_in
            # asserts it stays ``{memory_id, anchor_id, facts}``), and no caller needs
            # the number. Use ``links.stats()`` to observe it.
            self.links.link_after_write(
                project_id=project_id,
                memory_id=episode.memory_id,
                session_key=session_key,
                created_at=episode.created_at,
            )
        if report is not None:
            # An existing row was reused when the write did not create a new
            # id — either the pre-check or ``l2.add``'s own dedup found it.
            report["reused"] = before is not None or episode.memory_id == getattr(before, "memory_id", None)
            report["memory_id"] = episode.memory_id
        return {
            "memory_id": episode.memory_id,
            "anchor_id": episode.anchor_id,
            "facts": decisions,
        }

    # ══ read: recall ════════════════════════════════════════════════════
    def recall(
        self,
        query: str,
        *,
        project_id: str,
        org_id: str | None = None,
        mode: Literal["auto", "fast"] = "auto",
        k_l2: int = 6,
        k_l3: int = 8,
        include_dormant: bool = False,
        as_of: str | None = None,
        explain: bool = False,
        # ``None`` means "whatever SearchOptions defaults to" (the forest). A
        # literal ``False`` default here is what made the forest unreachable
        # before: every caller that did not mention it silently got top-K, and
        # the selector never ran. Passing ``None`` through keeps one default in
        # one place instead of two that can drift apart.
        forest: bool | None = None,
        legacy_topk: bool = False,
        forest_k: int | None = None,
    ) -> SearchResult:
        overrides: dict[str, Any] = {
            "project_ids": [project_id],
            "mode": mode,
            "k_l2": k_l2,
            "k_l3": k_l3,
            "include_dormant": include_dormant,
            "as_of": as_of,
            "explain": explain,
            "legacy_topk": legacy_topk,
        }
        if forest is not None:
            overrides["forest"] = forest
        if forest_k is not None:
            overrides["forest_k"] = forest_k
        options = SearchOptions(**overrides)
        return self.retriever.search(query, options)

    def explain(self, *, edge_id: str | None = None, memory_id: str | None = None) -> dict[str, Any]:
        """Provenance chain for one belief or recollection: L3 -> L2 -> L0."""
        if edge_id:
            edge = self.l3.get_edge(edge_id)
            head = self.l3.get_entity(edge.head_id)
            tail = self.l3.get_entity(edge.tail_id)
            provenance = self.l3.provenance(edge_id)
            episodes = self.l2.by_ids(provenance["episode_ids"])
            return {
                "kind": "edge",
                "fact": f"{head.name} --{edge.relation}--> {tail.name}",
                "confidence": edge.confidence,
                "valid_from": edge.valid_from,
                "valid_to": edge.valid_to,
                "disputed": edge.disputed,
                "history": self.l3.history(edge_id),
                "episodes": [ep.to_row() for ep in episodes.values()],
                "anchors": [a.to_dict() for a in (self.anchors.get(x) for x in provenance["anchor_ids"]) if a],
            }
        if memory_id:
            episode = self.l2.get(memory_id)
            anchor = self.anchors.get(episode.anchor_id)
            return {
                "kind": "episode",
                "episode": episode.to_row(),
                "anchor": anchor.to_dict() if anchor else None,
            }
        raise ValidationError("explain() needs edge_id or memory_id")

    # ══ maintenance / observability ═════════════════════════════════════
    def run_maintenance(
        self, *, project_ids: list[str] | None = None, tasks: list[str] | None = None, force: bool = False
    ) -> list[TaskReport]:
        return self.maintenance.run_once(project_ids=project_ids, tasks=tasks, force=force)

    def stats(self, project_id: str | None = None) -> dict[str, Any]:
        return {
            "embedding": {
                "fingerprint": self.embeddings.fingerprint,
                "cache": self.embeddings.stats(),
                "vectors": self.store.vectors.health(),
            },
            "anchors": {"count": self.anchors.count()},
            "l2": self.l2.stats(project_id),
            "l3": self.l3.stats(project_id),
            "maintenance": self.maintenance.status(),
            "schema_version": self.store.get_meta("schema_version"),
        }

    # ══ convenience re-exports ══════════════════════════════════════════
    def recent_episodes(self, project_id: str, limit: int = 10) -> list[Episode]:
        return self.l2.recent([project_id], limit=limit)

    def entities(self, project_id: str) -> list[Entity]:
        rows = self.store.query(
            "SELECT * FROM l3_entities WHERE project_id = ? ORDER BY name", (project_id,)
        )
        return [self.l3._entity_from_row(r) for r in rows]

    def edges(self, project_id: str, *, current_only: bool = True) -> list[Edge]:
        extra = " AND valid_to IS NULL" if current_only else ""
        return [
            Edge.from_row(r)
            for r in self.store.query(
                f"SELECT * FROM l3_edges WHERE project_id = ?{extra}", (project_id,)
            )
        ]

    def forget_edge(self, edge_id: str, *, reason: str = "user_forget") -> Edge:
        """Soft forget: closes the validity interval, keeps the history."""
        return self.l3.close_edge(edge_id, reason=reason)
