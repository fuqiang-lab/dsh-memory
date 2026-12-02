"""L4 — procedural memory: the skill definition model.

Skills themselves are **files** (``<repo>/.agents/skills`` and
``~/.agents/skills``), not rows: see :mod:`memory_system.project_skills`. What
survives here is the declarative definition those files are parsed into, plus
the structural validation applied before one is written.

A skill definition is a declarative object, not code. The system stores,
renders and validates it; it never interprets it. That is what makes an
"agent-authored" skill safe to keep: the worst it can do is be bad advice.

The scope algebra, the attention-budgeted three-level rendering, the runtime
registry, the maturity pipeline and the archive/promotion layer were removed
along with their tables: nothing read them, so they only cost maintenance. A
skill now has exactly one scope question — "project or global?" — answered by
which directory it is written to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from .errors import ValidationError

Enforcement = Literal["soft", "hard"]

MAX_DESCRIPTION_CHARS = 15  # CJK characters, per the writing standard


# ══ definition ══════════════════════════════════════════════════════════


@dataclass(slots=True)
class Step:
    """One executable instruction in a skill body."""

    action: str
    # Tool this step is expected to use (drives prerequisite checks).
    tool: str | None = None
    args_hint: str | None = None
    # A failure here aborts the procedure (vs. being recoverable).
    critical: bool = False

    def signature(self) -> str:
        """Tool-level signature used for step-consistency comparison."""
        base = (self.tool or self.action or "").strip().lower()
        return re.sub(r"\s+", " ", base)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "tool": self.tool,
            "args_hint": self.args_hint,
            "critical": self.critical,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Step":
        return cls(
            action=str(data.get("action", "")),
            tool=data.get("tool"),
            args_hint=data.get("args_hint"),
            critical=bool(data.get("critical", False)),
        )


@dataclass(slots=True)
class SkillDefinition:
    """A versioned, declarative procedure."""

    title: str
    description: str
    when_to_use: str
    intent_labels: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    requires_tools: list[str] = field(default_factory=list)
    requires_entities: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    parameters: list[dict[str, Any]] = field(default_factory=list)
    fallback: str | None = None
    examples: list[str] = field(default_factory=list)
    success_criteria: str | None = None
    enforcement: Enforcement = "soft"
    resources: dict[str, str] = field(default_factory=dict)
    notes: str | None = None

    def search_text(self) -> str:
        parts = [
            self.title,
            self.description,
            self.when_to_use,
            " ".join(self.triggers),
            " ".join(self.intent_labels),
            " ".join(self.requires_tools),
            " ".join(self.requires_entities),
            " ".join(s.action for s in self.steps),
            " ".join(s.tool or "" for s in self.steps),
        ]
        return "\n".join(p for p in parts if p)

    def step_signature(self) -> list[str]:
        return [s.signature() for s in self.steps if s.signature()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "description": self.description,
            "when_to_use": self.when_to_use,
            "intent_labels": list(self.intent_labels),
            "triggers": list(self.triggers),
            "requires_tools": list(self.requires_tools),
            "requires_entities": list(self.requires_entities),
            "environment": dict(self.environment),
            "steps": [s.to_dict() for s in self.steps],
            "parameters": list(self.parameters),
            "fallback": self.fallback,
            "examples": list(self.examples),
            "success_criteria": self.success_criteria,
            "enforcement": self.enforcement,
            "resources": dict(self.resources),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillDefinition":
        return cls(
            title=str(data.get("title", "")),
            description=str(data.get("description", "")),
            when_to_use=str(data.get("when_to_use", "")),
            intent_labels=[str(x) for x in data.get("intent_labels", [])],
            triggers=[str(x) for x in data.get("triggers", [])],
            requires_tools=[str(x) for x in data.get("requires_tools", [])],
            requires_entities=[str(x) for x in data.get("requires_entities", [])],
            environment=dict(data.get("environment") or {}),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            parameters=list(data.get("parameters") or []),
            fallback=data.get("fallback"),
            examples=[str(x) for x in data.get("examples", [])],
            success_criteria=data.get("success_criteria"),
            enforcement=data.get("enforcement", "soft"),
            resources=dict(data.get("resources") or {}),
            notes=data.get("notes"),
        )


def validate_definition(definition: SkillDefinition) -> list[str]:
    """Structural validation. Returns human-readable problems (empty = valid)."""
    problems: list[str] = []
    if not (definition.title or "").strip():
        problems.append("title is required")
    if not (definition.description or "").strip():
        problems.append("description is required")
    if len(definition.description) > MAX_DESCRIPTION_CHARS * 2:
        problems.append(
            f"description should be <= {MAX_DESCRIPTION_CHARS * 2} characters "
            f"(attention budget), got {len(definition.description)}"
        )
    if not definition.steps:
        problems.append("at least one step is required")
    if len(definition.steps) > 40:
        problems.append("at most 40 steps; split the procedure")
    if definition.enforcement not in ("soft", "hard"):
        problems.append("enforcement must be soft or hard")
    if definition.enforcement == "hard" and not definition.success_criteria:
        problems.append("a hard-enforcement skill must state success_criteria")
    if not definition.triggers and not definition.intent_labels:
        problems.append("at least one trigger or intent label is required")
    for i, step in enumerate(definition.steps, 1):
        if not (step.action or "").strip():
            problems.append(f"step {i} has no action")
    return problems


def coerce_definition(raw: SkillDefinition | dict[str, Any]) -> SkillDefinition:
    definition = raw if isinstance(raw, SkillDefinition) else SkillDefinition.from_dict(raw)
    problems = validate_definition(definition)
    if problems:
        raise ValidationError("; ".join(problems))
    return definition