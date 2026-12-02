"""RAGAS metric computation (rubric 7.5 / AC-09).

Four metrics are required, and they split cleanly across the two halves of the
pipeline:

  RETRIEVAL half
    context_precision  Of the retrieved contexts, what proportion are actually
                       relevant, weighted by rank? Low value = the reranker is
                       admitting noise into the top-K.
    context_recall     Of the claims in the reference answer, what proportion
                       are supported by the retrieved contexts? Low value = the
                       necessary evidence was never fetched.

  GENERATION half
    faithfulness       Of the claims in the generated answer, what proportion
                       are entailed by the retrieved contexts?
                       Low value = hallucination.
    answer_relevancy   Does the answer actually address the question asked?
                       Low value = evasive or off-target output.

The diagnostic value is in the COMBINATION. High context_recall with low
faithfulness means retrieval worked and generation invented content: fix the
prompt. Low context_recall with high faithfulness means the model faithfully
reported the wrong evidence: fix retrieval.

RAGAS uses an LLM judge (Gemini here) and is therefore NOT bit-for-bit
deterministic. That is precisely why the deterministic metrics in
``metrics.py`` are computed and committed alongside it: the rubric's
"Deterministic" parameters are scored from those, and RAGAS supplies the
semantic layer on top.

The RAGAS public API has changed across 0.1.x / 0.2.x / 0.3.x. This module
probes for each variant and degrades gracefully, so a version bump downgrades
one report section rather than breaking the whole harness.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..logging_utils import get_logger
from ..schemas import RagasMetrics

log = get_logger("evaluation.ragas")


def _normalise_metric_name(name: str) -> str:
    mapping = {
        "context_precision": "context_precision",
        "llm_context_precision_with_reference": "context_precision",
        "context_recall": "context_recall",
        "llm_context_recall": "context_recall",
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy",
        "response_relevancy": "answer_relevancy",
        "semantic_similarity": "semantic_similarity",
    }
    return mapping.get(name.lower(), name.lower())


def compute_ragas_metrics(
    questions: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    references: Sequence[str],
    cfg: Dict[str, Any],
    judge_model: Optional[str] = None,
) -> RagasMetrics:
    """Compute the four required RAGAS metrics with Gemini as the judge LLM."""
    ragas_cfg = ((cfg.get("evaluation") or {}).get("ragas") or {})
    if not ragas_cfg.get("enabled", True):
        return RagasMetrics(computed=False, error="RAGAS disabled in config.")

    # Rows with an empty answer (correct abstentions) are excluded: faithfulness
    # and answer_relevancy are undefined for an empty response, and including
    # them would push those metrics toward zero for behaviour that is CORRECT.
    rows = [
        (q, a, list(c), r)
        for q, a, c, r in zip(questions, answers, contexts, references)
        if str(a).strip() and list(c)
    ]
    if not rows:
        return RagasMetrics(
            computed=False,
            error="No answerable rows: every question abstained or retrieved nothing.",
        )

    try:
        from ..generation.llm import build_langchain_llm
        from ..ingest.embedder import LangChainEmbeddingsAdapter, build_embedder

        model_name = str(judge_model or ragas_cfg.get("judge_model", "gemini-2.0-flash"))
        langchain_llm = build_langchain_llm(cfg, model_name)
        embeddings = LangChainEmbeddingsAdapter(build_embedder(cfg))

        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        judge = LangchainLLMWrapper(langchain_llm)
        judge_embeddings = LangchainEmbeddingsWrapper(embeddings)

        metrics = _build_metrics(judge, judge_embeddings)
        if not metrics:
            return RagasMetrics(computed=False, error="No RAGAS metrics importable.")

        result = _run_evaluate(rows, metrics, judge, judge_embeddings)
        if result is None:
            return RagasMetrics(computed=False, error="RAGAS evaluate() returned nothing.")

        scores = _extract_scores(result)
        return RagasMetrics(
            context_precision=scores.get("context_precision"),
            context_recall=scores.get("context_recall"),
            faithfulness=scores.get("faithfulness"),
            answer_relevancy=scores.get("answer_relevancy"),
            computed=bool(scores),
            error=None if scores else "RAGAS returned no parseable scores.",
        )

    except ImportError as exc:
        log.warning("RAGAS unavailable: %s", exc)
        return RagasMetrics(computed=False, error=f"ImportError: {exc}")
    except Exception as exc:  # pragma: no cover - network / version dependent
        log.error("RAGAS evaluation failed: %s: %s", type(exc).__name__, exc)
        return RagasMetrics(computed=False, error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Version-tolerant plumbing
# --------------------------------------------------------------------------- #
def _build_metrics(judge: Any, judge_embeddings: Any) -> List[Any]:
    metrics: List[Any] = []

    # 0.2.x / 0.3.x class-based API
    try:
        from ragas.metrics import (  # type: ignore
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )

        metrics = [
            LLMContextPrecisionWithReference(llm=judge),
            LLMContextRecall(llm=judge),
            Faithfulness(llm=judge),
            ResponseRelevancy(llm=judge, embeddings=judge_embeddings),
        ]
        log.info("Using RAGAS class-based metric API.")
        return metrics
    except ImportError:
        pass

    # 0.1.x module-level singletons
    try:
        from ragas.metrics import (  # type: ignore
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        metrics = [context_precision, context_recall, faithfulness, answer_relevancy]
        log.info("Using RAGAS legacy singleton metric API.")
        return metrics
    except ImportError:
        log.error("Neither RAGAS metric API could be imported.")
    return metrics


def _run_evaluate(rows: Sequence[tuple], metrics: List[Any],
                  judge: Any, judge_embeddings: Any) -> Optional[Any]:
    from ragas import evaluate  # type: ignore

    questions = [r[0] for r in rows]
    answers = [r[1] for r in rows]
    contexts = [r[2] for r in rows]
    references = [r[3] for r in rows]

    # Preferred: 0.2.x+ EvaluationDataset
    try:
        from ragas import EvaluationDataset, SingleTurnSample  # type: ignore

        samples = [
            SingleTurnSample(
                user_input=q,
                response=a,
                retrieved_contexts=list(c),
                reference=r,
            )
            for q, a, c, r in rows
        ]
        dataset = EvaluationDataset(samples=samples)
        log.info("Running RAGAS on %d samples (EvaluationDataset API)...", len(samples))
        return evaluate(dataset=dataset, metrics=metrics, llm=judge,
                        embeddings=judge_embeddings, show_progress=True)
    except Exception as exc:
        log.warning("EvaluationDataset path failed (%s); trying HF Dataset.", exc)

    # Fallback: HuggingFace Dataset with legacy column names
    try:
        from datasets import Dataset  # type: ignore

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": references,
                "reference": references,
                "user_input": questions,
                "response": answers,
                "retrieved_contexts": contexts,
            }
        )
        log.info("Running RAGAS on %d samples (HF Dataset API)...", len(questions))
        return evaluate(dataset, metrics=metrics, llm=judge, embeddings=judge_embeddings)
    except Exception as exc:  # pragma: no cover
        log.error("Both RAGAS dataset paths failed: %s", exc)
        return None


def _extract_scores(result: Any) -> Dict[str, float]:
    """Pull a flat ``{metric: mean_score}`` map out of any RAGAS result object."""
    scores: Dict[str, float] = {}

    # Newer versions expose ._repr_dict or behave like a mapping.
    for attr in ("_repr_dict", "scores"):
        candidate = getattr(result, attr, None)
        if isinstance(candidate, dict):
            for key, value in candidate.items():
                _accumulate(scores, key, value)
            if scores:
                return _finalise(scores)

    if isinstance(result, dict):
        for key, value in result.items():
            _accumulate(scores, key, value)
        if scores:
            return _finalise(scores)

    # DataFrame fallback.
    try:
        frame = result.to_pandas()
        for column in frame.columns:
            name = _normalise_metric_name(str(column))
            if name in {"context_precision", "context_recall", "faithfulness",
                        "answer_relevancy"}:
                series = frame[column].dropna()
                if len(series):
                    scores[name] = float(series.mean())
    except Exception:  # pragma: no cover
        pass

    return _finalise(scores)


def _accumulate(scores: Dict[str, float], key: str, value: Any) -> None:
    name = _normalise_metric_name(str(key))
    if name not in {"context_precision", "context_recall", "faithfulness",
                    "answer_relevancy"}:
        return
    try:
        if isinstance(value, (list, tuple)):
            clean = [float(v) for v in value if v is not None]
            if clean:
                scores[name] = sum(clean) / len(clean)
        else:
            scores[name] = float(value)
    except (TypeError, ValueError):
        pass


def _finalise(scores: Dict[str, float]) -> Dict[str, float]:
    """Drop NaN/inf. RAGAS emits NaN when its judge jobs fail, and a NaN that
    reaches the report poisons every downstream comparison (NaN is truthy)."""
    import math

    out: Dict[str, float] = {}
    for k, v in scores.items():
        f = float(v)
        if not (math.isnan(f) or math.isinf(f)):
            out[k] = round(f, 4)
        else:
            log.warning("RAGAS metric %s was NaN; omitting from the report.", k)
    return out
