"""Configuration for the whole memory system.

Every numeric guard in the design document is a field here so an embedder can
tune behaviour without editing code. Defaults follow the design document where
it is explicit; where this implementation had to choose (see
``docs/DESIGN.md`` §'Divergences') the choice is recorded next to the field.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Clock = Literal["utc", "local"]


@dataclass(slots=True)
class EmbeddingConfig:
    """Which embedding backend to use and how to size vectors.

    ``provider="hash"`` is the dependency-free default: deterministic feature
    hashing over character n-grams. It gives real lexical-semantic locality for
    a small corpus but is **not** a semantic model. Production deployments
    should point ``provider="http"`` at a real embedding service so that
    ``cosine_similarity`` means what L2/L3 scoring assumes it means.

    ``preset="qwen3"`` fills in the recommended production endpoint
    (Qwen3-Embedding-0.6B, 1024 dims) so the common case is one line.
    """

    provider: Literal["hash", "http", "callable"] = "hash"
    dim: int = 256
    # Named endpoint preset; when set it overrides provider/url/model/dim.
    preset: Literal["qwen3", "bge-m3", "nomic-embed-text"] | None = None
    # --- hash backend ---
    hash_ngram: tuple[int, ...] = (1, 2, 3)
    # --- http backend ---
    http_url: str | None = None
    http_model: str | None = None
    http_api_key: str | None = None
    http_timeout_s: float = 20.0
    http_batch: int = 64
    # Startup probe. "warn" logs and continues, "raise" refuses to open,
    # "fallback" silently degrades to the hash backend (data must then be
    # re-embedded later — only sane for a fresh database).
    on_unavailable: Literal["warn", "raise", "fallback"] = "warn"
    # Normalize every vector to unit length so cosine == dot product.
    normalize: bool = True

    def with_preset(self) -> "EmbeddingConfig":
        """Return a copy with a named preset applied."""
        if not self.preset:
            return self
        spec = EMBEDDING_PRESETS.get(self.preset)
        if spec is None:
            raise ValueError(f"unknown embedding preset: {self.preset}")
        out = dataclasses.replace(self)
        out.provider = "http"
        out.http_url = self.http_url or spec["url"]
        out.http_model = self.http_model or spec["model"]
        out.dim = spec["dim"] if self.dim in (0, 256) else self.dim
        return out


# Recommended endpoints. All are OpenAI-compatible, so they work through the
# same HttpEmbedding client (Ollama, vLLM, LM Studio, TEI, … all speak it).
EMBEDDING_PRESETS: dict[str, dict] = {
    # Best quality/size tradeoff for mixed CJK+English coding memory:
    # 1024 dims, 32K context, strong multilingual and code retrieval.
    "qwen3": {
        "url": "http://localhost:11434/v1/embeddings",
        "model": "qwen3-embedding:0.6b",
        "dim": 1024,
    },
    # Solid multilingual all-rounder; slightly weaker than Qwen3-Embedding.
    "bge-m3": {
        "url": "http://localhost:11434/v1/embeddings",
        "model": "bge-m3",
        "dim": 1024,
    },
    # Small and fast, English-heavy; weakest for Chinese content.
    "nomic-embed-text": {
        "url": "http://localhost:11434/v1/embeddings",
        "model": "nomic-embed-text",
        "dim": 768,
    },
}


@dataclass(slots=True)
class LexicalConfig:
    """Tokenizer used by the FTS5 lexical index and by intent matching."""

    tokenizer: Literal["auto", "unicode", "jieba"] = "auto"
    # Terms longer than this are dropped (they behave like stopwords in FTS).
    max_term_len: int = 24


@dataclass(slots=True)
class L2Config:
    """Episodic memory: exponential forgetting with access reinforcement."""

    # S = base_stability_hours * importance * (1 + beta * ln(1 + access_count))
    #
    # 360 h = 15 days. It was 24 h, which made a memory of importance 0.72 fade
    # out of ``active`` after ~17 h without an access and reach ``archived`` in
    # ~4 days. On a real store that archived 95.4% of 1213 memories (1157
    # archived / 17 active): recall excludes archived rows by default, so the
    # memory system looked empty while the data was all still there. A
    # fortnight-plus horizon matches how long a work thread stays relevant.
    #
    # This value is the *default*; ``forgetting.stability_days`` in ``meta``
    # overrides it at open (see ``MemorySystem._apply_forgetting_override``) so
    # the settings page can change it without a restart or a config edit.
    base_stability_hours: float = 360.0
    beta: float = 0.5
    # Retention of a freshly written memory at importance 1.0, access 0:
    # exp(-0/360) = 1.0; at 360h it is exp(-1) ≈ 0.368.
    active_threshold: float = 0.30
    dormant_threshold: float = 0.05
    # final_score = similarity * (floor + (1 - floor) * retention)
    retention_floor: float = 0.20
    # Hard floor on `importance` accepted from a model; 0 would mean an
    # infallible-in-one-day memory, which is never what a model intends.
    min_importance: float = 0.05
    default_importance: float = 0.5
    # Retrieval touches every returned row's access counters (spacing effect).
    reinforce_on_retrieve: bool = True
    default_include_dormant: bool = False
    # Below this blended similarity a candidate is dropped before re-ranking:
    # multiplying a near-zero similarity by a high retention would otherwise
    # promote irrelevant-but-fresh rows.
    #
    # The floor depends on what "similarity" means for the active backend, so
    # it is expressed per backend rather than as one number. A real embedding
    # model puts unrelated text near 0 and synonyms near 0.8; character-ngram
    # feature hashing is wider: unrelated English phrases land at 0.26-0.41
    # (dim 128 / 256, measured), unrelated CJK pairs near 0 (disjoint char
    # n-grams), and weakly related pairs start at ~0.49. The floor sits
    # between those bands; lexical (FTS) hits bypass it — they carry a real
    # term match, not a hashed embedding.
    min_similarity: float = 0.12
    # Applied instead of ``min_similarity`` when the provider is purely lexical.
    min_similarity_lexical: float = 0.45
    # Near-duplicate suppression on the write path.
    dedup_similarity: float = 0.95
    candidate_limit: int = 32


@dataclass(slots=True)
class RelationTypeSpec:
    """Consistency metadata registered for one relation type."""

    name: str
    cardinality: Literal["one", "many"] = "many"
    domain: tuple[str, ...] | None = None  # allowed head entity types; None = any
    range: tuple[str, ...] | None = None  # allowed tail entity types; None = any
    # Causal/hierarchical relations are checked for cycles.
    acyclic: bool = False
    inverse: str | None = None
    # Edge weight multiplier for graph traversal (1.0 = neutral).
    weight: float = 1.0
    description: str = ""


@dataclass(slots=True)
class L3Config:
    """Semantic graph: constraints, conflict resolution, retrieval."""

    relation_types: tuple[RelationTypeSpec, ...] = (
        RelationTypeSpec("is_a", cardinality="many", acyclic=True, weight=0.9,
                         description="subsumption; head is a kind of tail"),
        RelationTypeSpec("part_of", cardinality="many", acyclic=True, weight=0.9,
                         description="mereological containment"),
        RelationTypeSpec("causes", cardinality="many", acyclic=True, weight=0.8),
        RelationTypeSpec("depends_on", cardinality="many", acyclic=True, weight=0.8),
        RelationTypeSpec("owns", cardinality="one", weight=1.0),
        RelationTypeSpec("located_in", cardinality="one", weight=1.0),
        RelationTypeSpec("works_at", cardinality="one", weight=1.0),
        RelationTypeSpec("uses", cardinality="many", weight=1.0),
        RelationTypeSpec("related_to", cardinality="many", weight=0.6),
        RelationTypeSpec("contradicts", cardinality="many", weight=0.5),
    )
    # Unknown relation names are rejected unless this is on.
    allow_unknown_relations: bool = False
    # DESIGN §3.3 lists "no evidence" as a rejection reason, but hand-written
    # and imported edges legitimately have no provenance (nothing dereferences
    # their sources — see retrieval.edge_lost_its_sources), so the default
    # keeps accepting them. Strict hosts opt in here.
    require_evidence: bool = False
    # Conflict policy used when a write does not specify one.
    #   evidence : resolve by evidence strength (default)
    #   last_write : newest recorded_at wins
    #   defer : record both, mark both tail edges `disputed`
    default_conflict_policy: Literal["evidence", "last_write", "defer"] = "evidence"
    # Minimum confidence for an edge to be written at all.
    min_confidence: float = 0.0
    # --- fast path ---
    fast_seed_k: int = 8
    # Below this cosine an entity is not a seed at all (0 would admit
    # orthogonal-but-unrelated nodes and flood the expansion with noise).
    min_seed_similarity: float = 0.08
    fast_max_hops: int = 2
    fast_hop_decay: float = 0.55
    fast_max_nodes: int = 400
    # Wall-clock budget for graph *expansion*. Seeding (knn + FTS + one cached
    # adjacency read) runs first because it is bounded by config, not by the
    # graph: a slow seed read would otherwise turn the budget into "return
    # nothing" on machines that are merely cold.
    fast_timeout_ms: int = 200
    # --- fusion ---
    rrf_k: int = 60
    # Edge types that are always traversable (precondition for the whitelist).
    traversal_edge_allowlist: tuple[str, ...] | None = None  # None = all


#: Kept as a name so ``MemoryConfig.l4`` and existing config files keep loading;
#: nothing in this build reads its fields. The skill registry it configured is
#: gone (skills are files), so the knobs were removed rather than left as
#: settings that silently do nothing.
@dataclass(slots=True)
class L4Config:
    """Retained for config compatibility; no field is consumed."""


@dataclass(slots=True)
class ForestConfig:
    """Query-aware evidence forest (GraphMemix §3.3-§3.5).

    Recall selects an evidence *forest* -- a node set plus a trusted edge set --
    instead of cutting a re-ranked list at top-K. The knobs are grouped by the
    paper's stage so a reader can map each one back to a section.

    Naming: ``L`` seeds, ``H`` hops, ``M`` candidates, ``K`` reader budget, and
    ``kappa``/``lam``/``alpha``/``tau``/``delta`` as in Eqs. 6, 9, 11. The
    ``*_s`` suffix marks wall-clock guards that the paper has no equivalent of
    (it reports offline cost; recall here must answer inside a tool call).
    """

    # ── §3.3 candidate graph: bounded so nothing downstream scales with the store
    # Seeds per view. The paper uses L=24 over fused multi-view retrieval.
    seed_l: int = 24
    # Expansion hops from the seed set. H=1 in the paper: context local to an
    # anchor, not a walk across the whole graph.
    expand_h: int = 1
    # Hard cap on the candidate pool. The pooled selector's cost is
    # O(M^2) for the relation pass and the exact refinement is bounded
    # separately, so this is the one number that must not grow with the store.
    candidate_m: int = 48
    # Mutual k-NN size for semantic edges (paper: k=8).
    knn_k: int = 8
    # Cosine below which a semantic edge is not worth recording.
    knn_min_similarity: float = 0.35
    # Wall-clock ceiling for graph construction. Seeds are cheap; expansion is
    # the part that could balloon on a dense link graph.
    graph_timeout_ms: int = 250

    # ── §3.4 evidence utility
    # p_i = sigmoid(tau * [alpha * s_i + (1-alpha) * v_i - delta])
    #
    # These three are not free parameters: they must place an *expanded* node
    # (s_i = 0, v_i = floor) strictly below kappa, or the forest loses its
    # accounting. Measured with alpha=0.65, floor=0.35, tau=6, delta=0.55:
    #
    #     expanded (s=0.0) -> p 0.071     alone it is dropped by the objective
    #     seed      (s=0.5) -> p 0.426
    #     seed      (s=0.7) -> p 0.711
    #     seed      (s=0.9) -> p 0.891     usable on its own
    #
    # delta alone cannot do it (the shifted point is always above 0.5), so the
    # separation has to come from tau as well: kappa=0.12 is a *score* threshold
    # that sits above the "reached only by structure" band by construction.
    alpha: float = 0.65  # weight on retrieval similarity vs verifier support
    tau: float = 6.0     # scale: turns a [0,1] blend into a discriminating score
    delta: float = 0.55  # offset: what counts as "barely relevant" -> p ~ 0.5
    # Structural stand-in for the LLM node verifier. When a real verifier is
    # injected its score replaces ``v_i``; this floor is what a memory with no
    # independent signal is worth.
    structural_support_floor: float = 0.35
    # Upper bound on an *expanded* node's support (``evidence.anchor_support``).
    #
    # An expanded node must not clear κ on its own, or it stops being context and
    # becomes an independent chain that costs its anchor a slot -- measured as a
    # recovered memory arriving with ``edges: []`` and its anchor missing. With
    # ``p = σ(τ[α·s + (1−α)·v − δ])`` and ``s = 0``, the largest ``v`` that keeps
    # ``p < κ = 0.12`` is 0.6227; 0.62 is that bound rounded down, leaving a
    # margin. Keep ``floor < ceiling``: the pair defines the band expansions are
    # scored in, and collapsing it re-flattens every expanded node to one value.
    anchor_support_ceiling: float = 0.62

    # ── §3.4 role gating (ECV substitute)
    # Two memories this similar say the same thing: ``redundant``, no
    # structural credit. Chosen above L2's own dedup_similarity (0.95) since a
    # legitimate clarification can restate most of an anchor.
    redundant_similarity: float = 0.82
    # Below this similarity a neighbour is not "about the same thing" and earns
    # no `clarification`/`corroboration` role.
    relevant_similarity: float = 0.30
    # Reliability ceilings per schema kind (paper: w_schema). These are the
    # SAME numbers ``links.WEIGHTS`` uses, duplicated here as the forest's own
    # ceiling so tuning link writing cannot silently retune selection.
    schema_ceiling_same_session: float = 0.9
    schema_ceiling_consecutive: float = 0.5
    schema_ceiling_semantic: float = 0.7

    # ── §3.5 objective
    # kappa = cost of opening an independent evidence chain. The paper uses
    # 0.2 for the fixed-K proposal and 0.12 for the exact refinement; both are
    # kept because the two stages play different roles.
    kappa_prop: float = 0.2
    kappa: float = 0.12
    lam: float = 0.1
    # 2^N subset enumeration cap inside the frozen proposal. Above this the
    # solver reports degraded rather than silently approximating.
    max_exact_subsets: int = 16

    # ── serialization / reader budget
    # The selection is bounded by the objective, not by this number; the budget
    # only limits what is *serialized* for the reader.
    reader_budget_tokens: int = 2000
    reader_max_items: int = 16


@dataclass(slots=True)
class MaintenanceConfig:
    """Background cadence, expressed as attempts per `Maintenance.run_once`."""

    decay_interval_s: int = 3600


@dataclass(slots=True)
class MemoryConfig:
    """Top-level configuration."""

    db_path: Path | str = ":memory:"
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    lexical: LexicalConfig = field(default_factory=LexicalConfig)
    l2: L2Config = field(default_factory=L2Config)
    l3: L3Config = field(default_factory=L3Config)
    forest: ForestConfig = field(default_factory=ForestConfig)
    l4: L4Config = field(default_factory=L4Config)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    # Scope weights: project rows are twice as expensive to share across projects.
    cross_project_decay: float = 0.5
    clock: Clock = "utc"
    # WAL is right for a long-lived plugin process; off for :memory:.
    journal_mode: str = "WAL"
    # How many versions of an entity's mutable attributes to retain.
    attribute_history_limit: int = 20

    @classmethod
    def for_home(cls, home: Path | str, **overrides) -> "MemoryConfig":
        """Convenience: store one SQLite file under ``home``.

        Accepts ``embedding_preset=`` for the common case::

            MemoryConfig.for_home("~/.dsh/memory", embedding_preset="qwen3")
        """
        home = Path(home)
        home.mkdir(parents=True, exist_ok=True)
        preset = overrides.pop("embedding_preset", None)
        config = cls(db_path=home / "memory.db", **overrides)
        if preset:
            config.embedding.preset = preset
            applied = config.embedding.with_preset()
            config.embedding = applied
        return config

    def relation_spec(self, name: str) -> RelationTypeSpec | None:
        for spec in self.l3.relation_types:
            if spec.name == name:
                return spec
        return None

    def with_(self, **overrides) -> "MemoryConfig":
        """Return a copy with shallow-branch replacements for named config groups.

        ``config.with_(l2=L2Config(dedup_similarity=0.9))`` keeps everything else.
        """
        kwargs = {k: v for k, v in overrides.items() if hasattr(self, k)}
        return dataclasses.replace(self, **kwargs)