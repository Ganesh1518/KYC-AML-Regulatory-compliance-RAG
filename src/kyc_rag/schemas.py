"""Pydantic v2 schemas.

AC-06: answers are returned as a *validated* structured object containing the
answer text, clause-level citations, the applicable rule/obligation, the
threshold or timeline, the required action, and a grounding/confidence
indicator.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class RegulationFamily(str, Enum):
    KYC = "KYC"
    AML = "AML"
    SANCTIONS = "SANCTIONS"
    UNKNOWN = "UNKNOWN"


class DocType(str, Enum):
    REGULATION = "regulation"
    INTERNAL_POLICY = "internal_policy"
    TYPOLOGY = "typology"
    SOP = "sop"
    GUIDANCE = "guidance"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    OUT_OF_SCOPE = "out_of_scope"
    ERROR = "error"


class FailureCategory(str, Enum):
    """Failure taxonomy required by rubric 7.5 (4 marks)."""

    NONE = "none"
    RETRIEVAL_FAILURE = "retrieval_failure"       # evidence never reached the LLM
    GROUNDING_FAILURE = "grounding_failure"       # evidence present, answer unsupported
    SYNTHESIS_FAILURE = "synthesis_failure"       # evidence present+used, reasoning wrong
    ABSTENTION_FAILURE = "abstention_failure"     # abstained when it should have answered
    OVER_ANSWER_FAILURE = "over_answer_failure"   # answered when it should have abstained
    SCHEMA_FAILURE = "schema_failure"             # structured output invalid


class QueryTransformMode(str, Enum):
    NONE = "none"
    REWRITE = "rewrite"
    EXPAND = "expand"
    DECOMPOSE = "decompose"


# --------------------------------------------------------------------------- #
# Chunk / metadata
# --------------------------------------------------------------------------- #
class ChunkMetadata(BaseModel):
    """Metadata schema persisted alongside every vector (rubric 7.2)."""

    model_config = ConfigDict(use_enum_values=True, extra="allow")

    doc_id: str
    doc_title: str = ""
    doc_type: str = DocType.REGULATION.value
    regulation_family: str = RegulationFamily.UNKNOWN.value
    jurisdiction: str = "Synthetica"
    doc_version: str = "1.0"

    section_path: str = Field(..., description="Clause identifier, e.g. '4.2.1'")
    heading: str = ""
    parent_path: List[str] = Field(default_factory=list)
    parent_section_id: str = ""

    part_index: int = 0
    n_parts: int = 1

    # Clause ids absorbed into this chunk by the sub-minimum merge pass. Their
    # text is physically present here, so a citation to any of them is valid.
    merged_clause_ids: List[str] = Field(default_factory=list)

    char_start: int = 0
    char_end: int = 0
    token_count: int = 0

    chunk_hash: str = ""
    chunker_version: str = "1.2"
    embedding_model: str = ""
    ingested_at: str = ""

    @property
    def citation_id(self) -> str:
        """Stable clause-level citation key, e.g. ``SYN-AML-REG-001#4.3.1``."""
        return f"{self.doc_id}#{self.section_path}"

    def all_citation_ids(self) -> List[str]:
        """The primary citation plus any clause merged into this chunk."""
        return [self.citation_id] + [
            f"{self.doc_id}#{cid}" for cid in self.merged_clause_ids
        ]


class Chunk(BaseModel):
    """One indexed unit: a leaf clause (or a token-guarded part of one)."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    text: str                    # raw clause text (verbatim provenance)
    embed_text: str              # text actually embedded (may carry a header)
    context_text: str = ""       # widened parent text used at generation time
    metadata: ChunkMetadata

    @staticmethod
    def make_id(doc_id: str, section_path: str, part_index: int, text: str) -> str:
        """Deterministic id -> idempotent re-ingestion (AC-01)."""
        raw = f"{doc_id}|{section_path}|{part_index}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------- #
# Retrieval results
# --------------------------------------------------------------------------- #
class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="allow")

    chunk_id: str
    text: str
    context_text: str = ""
    metadata: ChunkMetadata

    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_score: Optional[float] = None
    sparse_rank: Optional[int] = None
    fused_score: Optional[float] = None
    fused_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    rerank_rank: Optional[int] = None
    routing_boost: float = 0.0

    @property
    def citation_id(self) -> str:
        return self.metadata.citation_id

    @property
    def final_score(self) -> float:
        for value in (self.rerank_score, self.fused_score, self.dense_score, self.sparse_score):
            if value is not None:
                return float(value)
        return 0.0


class TransformedQuery(BaseModel):
    original: str
    mode: str = QueryTransformMode.NONE.value
    rewritten: str = ""
    subqueries: List[str] = Field(default_factory=list)
    expansion_terms: List[str] = Field(default_factory=list)
    routed_family: str = RegulationFamily.UNKNOWN.value
    routing_confidence: float = 0.0
    used_llm: bool = False

    def all_queries(self) -> List[str]:
        """Every query string that should be issued to the retrievers."""
        out: List[str] = [self.original]
        if self.rewritten and self.rewritten.strip() != self.original.strip():
            out.append(self.rewritten)
        out.extend(q for q in self.subqueries if q.strip())
        # de-duplicate, order preserved (determinism)
        seen: set[str] = set()
        unique: List[str] = []
        for q in out:
            key = q.strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(q.strip())
        return unique


class RetrievalResult(BaseModel):
    query: str
    transformed: Optional[TransformedQuery] = None
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    n_dense_candidates: int = 0
    n_sparse_candidates: int = 0
    n_fused_candidates: int = 0
    corrective_retries: int = 0
    latency_ms: float = 0.0

    def top_score(self) -> float:
        return max((c.final_score for c in self.chunks), default=0.0)


# --------------------------------------------------------------------------- #
# Generation output (AC-06)
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    """A clause-level citation (AC-02)."""

    model_config = ConfigDict(extra="allow")

    doc_id: str = Field(..., description="Source document identifier")
    section_path: str = Field(..., description="Clause / section id, e.g. '4.3.1'")
    heading: str = ""
    doc_title: str = ""
    quote: str = Field("", description="Short verbatim span supporting the claim")

    @field_validator("section_path")
    @classmethod
    def _non_empty_section(cls, v: str) -> str:
        if not str(v).strip():
            raise ValueError("section_path must be a non-empty clause identifier")
        return str(v).strip()

    @property
    def citation_id(self) -> str:
        return f"{self.doc_id}#{self.section_path}"

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"[{self.doc_id} §{self.section_path}]"


class ObligationDetail(BaseModel):
    """Domain-specific extraction demanded by the problem statement."""

    model_config = ConfigDict(extra="allow")

    applicable_rule: str = Field("", description="The obligation/rule that applies")
    regulation_family: str = RegulationFamily.UNKNOWN.value
    threshold: Optional[str] = Field(None, description="Numeric threshold, if any")
    timeline: Optional[str] = Field(None, description="Deadline / frequency, if any")
    required_action: str = Field("", description="What the institution must do")
    responsible_party: Optional[str] = None


class ComplianceAnswer(BaseModel):
    """The single validated object every query returns (AC-06)."""

    model_config = ConfigDict(use_enum_values=True, extra="forbid")

    question: str
    status: str = AnswerStatus.ANSWERED.value
    answer: str = ""
    citations: List[Citation] = Field(default_factory=list)
    obligation: ObligationDetail = Field(default_factory=ObligationDetail)

    confidence: float = Field(0.0, ge=0.0, le=1.0)
    grounding_score: float = Field(0.0, ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: Optional[str] = None

    # provenance / reproducibility
    retrieved_chunk_ids: List[str] = Field(default_factory=list)
    contexts: List[str] = Field(default_factory=list)
    model_name: str = ""
    query_transform_mode: str = QueryTransformMode.NONE.value
    routed_family: str = RegulationFamily.UNKNOWN.value
    latency_ms: float = 0.0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0

    disclaimer: str = (
        "Informational only. This is not legal or compliance advice and is not a "
        "definitive determination. Verify against the cited source clauses and "
        "escalate to the MLRO or Legal where a decision is required."
    )

    @model_validator(mode="after")
    def _enforce_citation_rule(self) -> "ComplianceAnswer":
        """AC-02 + Grounding & Advice Rule: a substantive answer must cite."""
        answered = self.status == AnswerStatus.ANSWERED.value and not self.abstained
        if answered and len(self.citations) == 0:
            self.status = AnswerStatus.ABSTAINED.value
            self.abstained = True
            self.abstention_reason = (
                "Citation guardrail: the generator produced no clause-level "
                "citation, so the answer was withheld."
            )
            self.confidence = min(self.confidence, 0.2)
        return self

    def citation_ids(self) -> List[str]:
        return [c.citation_id for c in self.citations]

    def to_display(self) -> str:  # pragma: no cover - display only
        if self.abstained:
            return f"[ABSTAINED] {self.abstention_reason or self.answer}"
        cites = ", ".join(str(c) for c in self.citations)
        return f"{self.answer}\n\nCitations: {cites}"


class LLMDraft(BaseModel):
    """The raw JSON contract the LLM is asked to satisfy (kept permissive)."""

    model_config = ConfigDict(extra="ignore")

    answer: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    applicable_rule: str = ""
    threshold: Optional[str] = None
    timeline: Optional[str] = None
    required_action: str = ""
    responsible_party: Optional[str] = None
    confidence: float = 0.0
    sufficient_evidence: bool = True
    abstention_reason: Optional[str] = None

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _coerce_null_strings(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("answer", "applicable_rule", "required_action", mode="before")
    @classmethod
    def _null_to_empty(cls, v: Any) -> str:
        """The model is told to use null for absent values, and does so even for
        fields typed as str. Coerce rather than reject: a missing rule label is
        not a reason to discard an otherwise well-formed, cited answer."""
        return "" if v is None else str(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v: Any) -> float:
        try:
            value = float(v)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, value))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class GoldenItem(BaseModel):
    """One entry of the committed golden evaluation set (AC-08)."""

    model_config = ConfigDict(extra="allow")

    id: str
    ac_refs: List[str] = Field(default_factory=list, description="AC-NN traceability")
    question: str
    reference_answer: str
    expected_contexts: List[str] = Field(
        default_factory=list, description="Ground-truth citation ids, 'DOC#clause'"
    )
    regulation_family: str = RegulationFamily.UNKNOWN.value
    question_type: str = "factual"     # factual | multi_part | ambiguous | out_of_scope
    should_abstain: bool = False
    expected_threshold: Optional[str] = None
    expected_timeline: Optional[str] = None


class RetrievalMetrics(BaseModel):
    """Deterministic, non-LLM retrieval metrics (no model judgment)."""

    n_questions: int = 0
    hit_rate_at_k: Dict[str, float] = Field(default_factory=dict)
    recall_at_k: Dict[str, float] = Field(default_factory=dict)
    precision_at_k: Dict[str, float] = Field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_10: float = 0.0
    map_score: float = 0.0


class RagasMetrics(BaseModel):
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    computed: bool = False
    error: Optional[str] = None


class EvalRecord(BaseModel):
    """Per-question evaluation row, including the failure classification."""

    model_config = ConfigDict(extra="allow")

    golden_id: str
    question: str
    ac_refs: List[str] = Field(default_factory=list)
    answer: str = ""
    abstained: bool = False
    should_abstain: bool = False
    abstention_correct: bool = False
    retrieved_citation_ids: List[str] = Field(default_factory=list)
    answer_citation_ids: List[str] = Field(default_factory=list)
    expected_contexts: List[str] = Field(default_factory=list)
    contexts: List[str] = Field(default_factory=list)
    reference_answer: str = ""
    hit_at_5: bool = False
    recall_at_5: float = 0.0
    reciprocal_rank: float = 0.0
    citation_precision: float = 0.0
    threshold_match: Optional[bool] = None
    timeline_match: Optional[bool] = None
    failure_category: str = FailureCategory.NONE.value
    failure_note: str = ""
    latency_ms: float = 0.0
    model_name: str = ""


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_name: str
    run_id: str
    timestamp: str
    fingerprint: Dict[str, Any] = Field(default_factory=dict)
    n_questions: int = 0
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    ragas: RagasMetrics = Field(default_factory=RagasMetrics)
    abstention_accuracy: float = 0.0
    citation_coverage: float = 0.0
    mean_latency_ms: float = 0.0
    failure_counts: Dict[str, int] = Field(default_factory=dict)
    records: List[EvalRecord] = Field(default_factory=list)
    gate_passed: Optional[bool] = None
    gate_breaches: List[str] = Field(default_factory=list)
