"""AC-09: RAGAS metrics committed as a report artefact.
AC-10: at least two LLMs compared with a written rationale."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

AC09 = "AC-09"
AC10 = "AC-10"


def test_ac09_ragas_metrics_are_configured(cfg):
    metrics = cfg.get_path("evaluation.ragas.metrics", [])
    for required in ("context_precision", "context_recall", "faithfulness",
                     "answer_relevancy"):
        assert required in metrics, f"{AC09}: '{required}' missing from config"
    assert "gemini" in str(cfg.get_path("evaluation.ragas.judge_model", "")).lower(), (
        f"{AC09}: the RAGAS judge must be Gemini"
    )


def test_ac09_ragas_module_degrades_gracefully(cfg):
    """A missing key or an incompatible RAGAS version must not crash the harness."""
    from kyc_rag.evaluation.ragas_eval import compute_ragas_metrics

    result = compute_ragas_metrics([], [], [], [], cfg)
    assert result.computed is False
    assert result.error, f"{AC09}: a skipped RAGAS run must record a reason"


def test_ac09_failure_taxonomy_classifies_each_mode():
    from kyc_rag.evaluation.failure_taxonomy import classify_failure
    from kyc_rag.schemas import FailureCategory, GoldenItem

    item = GoldenItem(
        id="T-1", question="q", reference_answer="r",
        expected_contexts=["DOC#1.1"], should_abstain=False,
    )

    category, _ = classify_failure(item, False, ["DOC#9.9"], ["DOC#9.9"], "text")
    assert category == FailureCategory.RETRIEVAL_FAILURE.value

    category, _ = classify_failure(item, False, ["DOC#1.1"], ["DOC#9.9"], "text")
    assert category == FailureCategory.GROUNDING_FAILURE.value

    category, _ = classify_failure(item, True, ["DOC#1.1"], [], "")
    assert category == FailureCategory.ABSTENTION_FAILURE.value

    abstain_item = GoldenItem(
        id="T-2", question="q", reference_answer="r",
        expected_contexts=[], should_abstain=True,
    )
    category, _ = classify_failure(abstain_item, False, [], [], "text")
    assert category == FailureCategory.OVER_ANSWER_FAILURE.value
    category, _ = classify_failure(abstain_item, True, [], [], "")
    assert category == FailureCategory.NONE.value

    numeric_item = GoldenItem(
        id="T-3", question="q", reference_answer="r",
        expected_contexts=["DOC#1.1"], should_abstain=False,
        expected_threshold="25 percent",
    )
    category, _ = classify_failure(
        numeric_item, False, ["DOC#1.1"], ["DOC#1.1"], "the threshold is 10 percent"
    )
    assert category == FailureCategory.SYNTHESIS_FAILURE.value
    category, _ = classify_failure(
        numeric_item, False, ["DOC#1.1"], ["DOC#1.1"], "the threshold is 25 percent"
    )
    assert category == FailureCategory.NONE.value


def test_ac09_regression_gate_detects_breaches(cfg):
    from kyc_rag.evaluation.harness import check_regression_gate
    from kyc_rag.schemas import EvalReport, RagasMetrics, RetrievalMetrics

    report = EvalReport(
        model_name="test", run_id="r", timestamp="t",
        retrieval=RetrievalMetrics(n_questions=1, recall_at_k={"5": 0.10}),
        ragas=RagasMetrics(computed=False),
        abstention_accuracy=0.10,
    )
    passed, breaches = check_regression_gate(cfg, report)
    assert passed is False and breaches, "regression gate failed to fire"

    good = EvalReport(
        model_name="test", run_id="r", timestamp="t",
        retrieval=RetrievalMetrics(n_questions=1, recall_at_k={"5": 1.0}),
        ragas=RagasMetrics(computed=False),
        abstention_accuracy=1.0,
    )
    passed, breaches = check_regression_gate(cfg, good)
    assert passed is True and breaches == []


def test_ac10_at_least_two_candidate_models_configured(cfg):
    candidates = cfg.get_path("generation.candidate_models", [])
    assert len(candidates) >= 2, f"{AC10}: at least two LLMs must be compared"
    assert all("gemini" in str(m).lower() for m in candidates), (
        f"{AC10}: Google Gemini is the only approved provider"
    )


def test_ac10_selection_weights_sum_to_one():
    from kyc_rag.evaluation.model_comparison import WEIGHTS

    assert sum(WEIGHTS.values()) == pytest.approx(1.0), (
        f"{AC10}: selection weights must sum to 1.0"
    )


def test_ac10_weighted_score_is_deterministic():
    from kyc_rag.evaluation.model_comparison import weighted_score
    from kyc_rag.schemas import EvalReport, RagasMetrics, RetrievalMetrics

    report = EvalReport(
        model_name="m", run_id="r", timestamp="t",
        retrieval=RetrievalMetrics(n_questions=1),
        ragas=RagasMetrics(faithfulness=0.8, answer_relevancy=0.7, computed=True),
        abstention_accuracy=0.9, citation_coverage=1.0,
    )
    # 0.30*0.8 + 0.25*0.9 + 0.20*0.7 + 0.15*1.0 + 0.10*0.0
    # = 0.24 + 0.225 + 0.14 + 0.15 + 0.0 = 0.755
    assert weighted_score(report) == pytest.approx(0.755, abs=1e-9)


def test_reports_directory_is_committed(cfg):
    reports = Path(cfg["paths"]["reports_dir"])
    assert reports.exists(), "reports/ must exist so artefacts can be committed"
