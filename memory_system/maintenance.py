"""Background maintenance: the *offline* half of the design.

Nothing here runs on the request path. Each task is idempotent, bounded, and
safe to run concurrently with reads (one SQLite writer at a time is enforced by
the store's transaction lock).

Tasks and their cadence (``MaintenanceConfig``):

* ``decay`` — recompute L2 retention states

That is the whole list now. The trajectory-mining (``consolidate``), community
(``communities``), skill-retirement (``archive_scan``) and promotion
(``promotions``) tasks each drove a table nothing read back, so they were
removed with their tables. What remains is the one task that changes behaviour:
the cached ``state`` column, which recall recomputes live and only uses to
filter listings.

``run_once`` is driven by a host tick (a cron job, a plugin timer, or a manual
call). The system deliberately does not own a thread: an embedded agent
process should decide its own scheduling policy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import MaintenanceConfig, MemoryConfig
from .l2 import EpisodicMemory
from .storage import Store, json_dumps, to_iso, utcnow


@dataclass(slots=True)
class TaskReport:
    name: str
    ran: bool
    duration_ms: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ran": self.ran,
            "duration_ms": round(self.duration_ms, 2),
            "detail": self.detail,
            "error": self.error,
        }


class Maintenance:
    def __init__(
        self,
        store: Store,
        config: MemoryConfig,
        *,
        episodic: EpisodicMemory,
    ) -> None:
        self.store = store
        self.config = config
        self.cfg: MaintenanceConfig = config.maintenance
        self.episodic = episodic

    # ── schedule ────────────────────────────────────────────────────────
    def _last_run(self, name: str) -> float:
        raw = self.store.get_meta(f"maint:{name}:at")
        try:
            return float(raw) if raw else 0.0
        except ValueError:
            return 0.0

    def _mark_run(self, name: str) -> None:
        self.store.set_meta(f"maint:{name}:at", str(time.time()))

    def due(self) -> list[str]:
        now = time.time()
        schedule = {"decay": self.cfg.decay_interval_s}
        return [name for name, interval in schedule.items() if now - self._last_run(name) >= interval]

    # ── entry point ─────────────────────────────────────────────────────
    def run_once(
        self,
        *,
        project_ids: list[str] | None = None,
        tasks: list[str] | None = None,
        force: bool = False,
    ) -> list[TaskReport]:
        """Run the due tasks (or the named ones; ``force`` ignores cadence)."""
        reports: list[TaskReport] = []
        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "decay": self._decay,
        }
        # ``force`` has to widen the candidate set, not just the guard below:
        # deriving ``wanted`` from ``due()`` first made a forced run on a fresh
        # database a no-op (nothing was due yet), which is the opposite of what
        # every caller asking for ``force=True`` means.
        if tasks:
            wanted = [name for name in tasks if name in handlers]
        elif force:
            wanted = list(handlers)
        else:
            wanted = self.due()
        for name in wanted:
            handler = handlers.get(name)
            if handler is None:
                continue
            if not force and name not in self.due():
                reports.append(TaskReport(name=name, ran=False, detail={"reason": "not_due"}))
                continue
            started = time.perf_counter()
            try:
                detail = handler()
                self._mark_run(name)
                reports.append(
                    TaskReport(
                        name=name,
                        ran=True,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        detail=detail,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - maintenance must not crash the host
                reports.append(
                    TaskReport(
                        name=name,
                        ran=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                self.store.execute(
                    "INSERT INTO events(event_id, kind, layer, project_id, detail, created_at) "
                    "VALUES (lower(hex(randomblob(8))), 'maintenance.failed', ?, NULL, ?, ?)",
                    (name, json_dumps({"error": str(exc)}), to_iso(utcnow())),
                )
        return reports

    # ── tasks ───────────────────────────────────────────────────────────
    def _decay(self) -> dict[str, Any]:
        return self.episodic.refresh_states(limit=self.config.l2.candidate_limit * 200)

    def status(self) -> dict[str, Any]:
        return {
            "due": self.due(),
            "last_run": {"decay": self._last_run("decay")},
        }