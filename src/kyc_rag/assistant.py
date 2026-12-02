"""End-to-end assistant: retrieval + grounded generation in one object.

This is the single entry point used by the CLI, the Streamlit UI and the
evaluation harness, so all three exercise byte-identical pipeline behaviour.
That equivalence is what makes the committed metrics honest evidence about the
system a user actually runs.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .config import RunFingerprint, has_api_key
from .generation.generator import GroundedGenerator, build_generator
from .generation.llm import GeminiLLM, build_llm
from .logging_utils import RunLogger, get_logger
from .retrieval.pipeline import HybridRetriever, build_retriever
from .schemas import AnswerStatus, ComplianceAnswer, RetrievalResult

log = get_logger("assistant")


class ComplianceAssistant:
    """Retrieval-augmented KYC/AML compliance assistant."""

    def __init__(self, cfg: Dict[str, Any], model_name: Optional[str] = None,
                 enable_generation: bool = True):
        self.cfg = cfg
        self.model_name = str(
            model_name or (cfg.get("generation") or {}).get("primary_model", "gemini-2.0-flash")
        )
        self.enable_generation = bool(enable_generation and has_api_key())
        if enable_generation and not self.enable_generation:
            log.warning(
                "GOOGLE_API_KEY is not set. Running in RETRIEVAL-ONLY mode: "
                "retrieval and retrieval metrics work, generation does not."
            )

        self.llm: Optional[GeminiLLM] = (
            build_llm(cfg, self.model_name) if self.enable_generation else None
        )
        self.retriever: HybridRetriever = build_retriever(cfg, llm=self.llm)
        self.generator: Optional[GroundedGenerator] = (
            build_generator(cfg, self.model_name, self.llm)
            if self.enable_generation else None
        )
        self.run_logger = (
            RunLogger(cfg["paths"]["logs_dir"],
                      mask=bool((cfg.get("logging") or {}).get("mask_pii", True)))
            if (cfg.get("logging") or {}).get("jsonl_run_log", True) else None
        )
        self.fingerprint = RunFingerprint.from_config(cfg, self.model_name)

    # ------------------------------------------------------------------ #
    def retrieve(self, question: str, top_k: Optional[int] = None) -> RetrievalResult:
        return self.retriever.retrieve(question, top_k=top_k)

    def ask(self, question: str, top_k: Optional[int] = None) -> ComplianceAnswer:
        """Full pipeline: transform -> hybrid retrieve -> fuse -> rerank -> generate."""
        started = time.perf_counter()
        retrieval = self.retrieve(question, top_k=top_k)

        if not self.enable_generation or self.generator is None:
            answer = ComplianceAnswer(
                question=question,
                status=AnswerStatus.ERROR.value,
                answer="",
                abstained=True,
                abstention_reason=(
                    "Generation is disabled because GOOGLE_API_KEY is not set. "
                    "Retrieval succeeded; see retrieved_chunk_ids for the evidence."
                ),
                retrieved_chunk_ids=[c.chunk_id for c in retrieval.chunks],
                contexts=[(c.context_text or c.text) for c in retrieval.chunks],
                model_name=self.model_name,
                routed_family=(
                    retrieval.transformed.routed_family if retrieval.transformed else "UNKNOWN"
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
            )
        else:
            answer = self.generator.generate(question, retrieval)
            answer.latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        if self.run_logger is not None:
            self.run_logger.log(
                "query",
                {
                    "question": question,
                    "status": answer.status,
                    "abstained": answer.abstained,
                    "citations": answer.citation_ids(),
                    "confidence": answer.confidence,
                    "grounding_score": answer.grounding_score,
                    "retrieved": answer.retrieved_chunk_ids,
                    "routed_family": answer.routed_family,
                    "transform_mode": answer.query_transform_mode,
                    "corrective_retries": retrieval.corrective_retries,
                    "latency_ms": answer.latency_ms,
                    "model": self.model_name,
                    "fingerprint": self.fingerprint.to_dict(),
                },
            )
        return answer

    def ask_many(self, questions: List[str], top_k: Optional[int] = None
                 ) -> List[ComplianceAnswer]:
        return [self.ask(q, top_k=top_k) for q in questions]

    def usage(self) -> Dict[str, Any]:
        return self.llm.usage_summary() if self.llm else {"model": self.model_name, "calls": 0}


def build_assistant(cfg: Dict[str, Any], model_name: Optional[str] = None,
                    enable_generation: bool = True) -> ComplianceAssistant:
    return ComplianceAssistant(cfg, model_name, enable_generation)
