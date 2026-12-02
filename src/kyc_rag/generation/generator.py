"""Grounded generation with citation validation and abstention (rubric 7.4).

Four independent guardrails run after the model responds. Each one can force an
abstention, so a hallucinated answer has to defeat all four to reach the user:

1. RETRIEVAL-SCORE GATE   - if the best normalised rerank score is below
                            ``abstention_threshold``, the pipeline abstains
                            BEFORE calling the LLM. No evidence, no answer, and
                            no token spend.
2. SELF-REPORTED SUFFICIENCY - the model's own ``sufficient_evidence`` flag.
3. CITATION VALIDATION    - every returned citation is checked against the
                            chunks that were actually retrieved. A citation to a
                            clause that was never in the context is dropped as a
                            fabrication. If nothing survives, the answer is
                            withheld by the Pydantic validator (AC-02).
4. CONFIDENCE FLOOR       - a self-reported confidence below ``min_confidence``
                            downgrades the answer to a low-confidence flag.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..logging_utils import get_logger
from ..schemas import (
    AnswerStatus,
    Citation,
    ComplianceAnswer,
    LLMDraft,
    ObligationDetail,
    RegulationFamily,
    RetrievalResult,
    RetrievedChunk,
)
from .llm import GeminiLLM, LLMError
from .prompts import SYSTEM_PROMPT, build_generation_prompt

log = get_logger("generation.generator")


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from an LLM response, tolerating fences and prose."""
    if not text or not text.strip():
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Brace matching, which survives trailing commentary.
    start = cleaned.find("{")
    if start < 0:
        return None
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(cleaned)):
        char = cleaned[i]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(cleaned[start:i + 1])
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class GroundedGenerator:
    """Turns retrieved evidence into a validated :class:`ComplianceAnswer`."""

    def __init__(self, cfg: Dict[str, Any], llm: Optional[GeminiLLM] = None,
                 model_name: Optional[str] = None):
        self.cfg = cfg
        gen = (cfg.get("generation") or {})
        grounding = gen.get("grounding") or {}
        self.require_citation = bool(grounding.get("require_citation", True))
        self.min_citations = int(grounding.get("min_citations", 1))
        self.abstention_threshold = float(grounding.get("abstention_threshold", 0.30))
        self.min_confidence = float(grounding.get("min_confidence", 0.40))
        self.max_context_chars = int(grounding.get("max_context_chars", 24000))
        self.model_name = str(model_name or gen.get("primary_model", "gemini-2.0-flash"))
        self.llm = llm or GeminiLLM(cfg, self.model_name)

    # ------------------------------------------------------------------ #
    def generate(self, question: str, retrieval: RetrievalResult) -> ComplianceAnswer:
        started = time.perf_counter()
        chunks = retrieval.chunks
        transformed = retrieval.transformed
        routed_family = (
            transformed.routed_family if transformed else RegulationFamily.UNKNOWN.value
        )
        transform_mode = transformed.mode if transformed else "none"
        contexts = [(c.context_text or c.text) for c in chunks]
        chunk_ids = [c.chunk_id for c in chunks]

        # ---- Guardrail 1: retrieval-score gate --------------------------- #
        best = retrieval.top_score()
        if not chunks or best < self.abstention_threshold:
            return self._abstain(
                question,
                reason=(
                    "No sufficiently relevant clause was retrieved from the "
                    f"corpus (best relevance {best:.3f} is below the required "
                    f"{self.abstention_threshold:.2f}). The corpus does not appear "
                    "to cover this question. Please refer it to the compliance "
                    "function."
                ),
                chunks=chunks,
                started=started,
                transform_mode=transform_mode,
                routed_family=routed_family,
                grounding_score=best,
            )

        # ---- Call the model ---------------------------------------------- #
        prompt = build_generation_prompt(question, chunks, self.max_context_chars)
        try:
            raw = self.llm.complete(prompt, system=SYSTEM_PROMPT)
        except LLMError as exc:  # NFR-05: fail gracefully, never crash
            log.error("Generation failed: %s", exc)
            answer = self._abstain(
                question,
                reason=f"The model provider could not be reached: {exc}",
                chunks=chunks, started=started,
                transform_mode=transform_mode, routed_family=routed_family,
                grounding_score=best,
            )
            answer.status = AnswerStatus.ERROR.value
            return answer

        payload = extract_json(raw)
        if payload is None:
            log.warning(
                "Model returned unparseable output (%d chars); abstaining. "
                "Tail: %r", len(raw), raw[-300:] if raw else ""
            )
            return self._abstain(
                question,
                reason="The model did not return valid structured output.",
                chunks=chunks, started=started,
                transform_mode=transform_mode, routed_family=routed_family,
                grounding_score=best,
            )

        try:
            draft = LLMDraft(**payload)
        except Exception as exc:
            log.warning("Draft failed schema validation (%s); abstaining.", exc)
            return self._abstain(
                question,
                reason=f"The model's structured output failed validation: {exc}",
                chunks=chunks, started=started,
                transform_mode=transform_mode, routed_family=routed_family,
                grounding_score=best,
            )

        # ---- Guardrail 2: self-reported sufficiency ---------------------- #
        if not draft.sufficient_evidence:
            return self._abstain(
                question,
                reason=(
                    draft.abstention_reason
                    or "The model judged the retrieved context insufficient."
                ),
                chunks=chunks, started=started,
                transform_mode=transform_mode, routed_family=routed_family,
                grounding_score=best,
            )

        # ---- Guardrail 3: citation validation ---------------------------- #
        citations, dropped = self._validate_citations(draft.citations, chunks)
        if dropped:
            log.warning(
                "Dropped %d fabricated citation(s) not present in the retrieved "
                "context: %s", len(dropped), dropped,
            )
        if self.require_citation and len(citations) < self.min_citations:
            return self._abstain(
                question,
                reason=(
                    "The generated answer could not be tied to a specific clause "
                    "in the retrieved corpus, so it was withheld under the "
                    "citation-required guardrail."
                ),
                chunks=chunks, started=started,
                transform_mode=transform_mode, routed_family=routed_family,
                grounding_score=best,
            )

        # ---- Guardrail 4: confidence floor ------------------------------- #
        confidence = float(draft.confidence)
        low_confidence = confidence < self.min_confidence
        grounding_score = round(min(1.0, 0.5 * best + 0.5 * confidence), 4)

        answer_text = (draft.answer or "").strip()
        if low_confidence and answer_text:
            answer_text = (
                "LOW CONFIDENCE - verify against the cited clauses before relying "
                f"on this. {answer_text}"
            )

        obligation = ObligationDetail(
            applicable_rule=(draft.applicable_rule or "").strip(),
            regulation_family=(
                citations and self._family_for(citations[0], chunks) or routed_family
            ),
            threshold=_clean_optional(draft.threshold),
            timeline=_clean_optional(draft.timeline),
            required_action=(draft.required_action or "").strip(),
            responsible_party=_clean_optional(draft.responsible_party),
        )

        elapsed = (time.perf_counter() - started) * 1000.0
        return ComplianceAnswer(
            question=question,
            status=AnswerStatus.ANSWERED.value,
            answer=answer_text,
            citations=citations,
            obligation=obligation,
            confidence=confidence,
            grounding_score=grounding_score,
            abstained=False,
            retrieved_chunk_ids=chunk_ids,
            contexts=contexts,
            model_name=self.model_name,
            query_transform_mode=transform_mode,
            routed_family=routed_family,
            latency_ms=round(elapsed, 1),
            prompt_tokens_est=GeminiLLM.estimate_tokens(prompt + SYSTEM_PROMPT),
            completion_tokens_est=GeminiLLM.estimate_tokens(raw),
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_citations(
        raw_citations: Sequence[Dict[str, Any]],
        chunks: Sequence[RetrievedChunk],
    ) -> Tuple[List[Citation], List[str]]:
        """Keep only citations that point at a clause actually retrieved."""
        allowed: Dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            # Includes clauses absorbed by the sub-minimum merge pass, whose
            # text is physically present in this chunk.
            for citation_id in chunk.metadata.all_citation_ids():
                allowed.setdefault(citation_id, chunk)

        kept: List[Citation] = []
        dropped: List[str] = []
        seen: set[str] = set()

        for item in raw_citations or []:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id", "") or "").strip()
            section = str(item.get("section_path", "") or "").strip().rstrip(".")
            if not doc_id or not section:
                continue
            key = f"{doc_id}#{section}"

            chunk = allowed.get(key)
            if chunk is None:
                # Accept a parent-section citation when the leaf was retrieved,
                # since parent expansion legitimately puts sibling clauses in
                # the context block.
                candidates = [
                    c for c in chunks
                    if c.metadata.doc_id == doc_id
                    and (
                        c.metadata.section_path.startswith(section + ".")
                        or section.startswith(c.metadata.parent_section_id + ".")
                        or c.metadata.parent_section_id == section
                    )
                ]
                if candidates:
                    chunk = candidates[0]
                else:
                    dropped.append(key)
                    continue

            if key in seen:
                continue
            seen.add(key)
            kept.append(
                Citation(
                    doc_id=doc_id,
                    section_path=section,
                    heading=chunk.metadata.heading,
                    doc_title=chunk.metadata.doc_title,
                    quote=str(item.get("quote", "") or "")[:300],
                )
            )
        return kept, dropped

    @staticmethod
    def _family_for(citation: Citation, chunks: Sequence[RetrievedChunk]) -> str:
        for chunk in chunks:
            if chunk.metadata.doc_id == citation.doc_id:
                return chunk.metadata.regulation_family
        return RegulationFamily.UNKNOWN.value

    def _abstain(self, question: str, reason: str, chunks: Sequence[RetrievedChunk],
                 started: float, transform_mode: str, routed_family: str,
                 grounding_score: float = 0.0) -> ComplianceAnswer:
        elapsed = (time.perf_counter() - started) * 1000.0
        return ComplianceAnswer(
            question=question,
            status=AnswerStatus.ABSTAINED.value,
            answer="",
            citations=[],
            obligation=ObligationDetail(regulation_family=routed_family),
            confidence=0.0,
            grounding_score=round(float(grounding_score), 4),
            abstained=True,
            abstention_reason=reason,
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            contexts=[(c.context_text or c.text) for c in chunks],
            model_name=self.model_name,
            query_transform_mode=transform_mode,
            routed_family=routed_family,
            latency_ms=round(elapsed, 1),
        )


def _clean_optional(value: Any) -> Optional[str]:
    """Normalise the many ways a model writes 'no value'."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na", "not stated", "-"}:
        return None
    return text


def build_generator(cfg: Dict[str, Any], model_name: Optional[str] = None,
                    llm: Optional[GeminiLLM] = None) -> GroundedGenerator:
    return GroundedGenerator(cfg, llm=llm, model_name=model_name)
