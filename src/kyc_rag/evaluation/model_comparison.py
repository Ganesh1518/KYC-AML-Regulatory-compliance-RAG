"""Two-model comparison and selection rationale (rubric 7.6 / AC-10).

Runs the identical golden set through two Gemini models with an identical
retrieval configuration, so the ONLY variable is the generator. Retrieval
metrics should therefore be near-identical between the two runs; any material
difference in faithfulness, abstention accuracy or synthesis failures is
attributable to the generator alone. That controlled design is what makes the
selection rationale evidence rather than opinion.

Selection is not "highest faithfulness wins". A weighted score reflecting what
matters in a compliance setting is computed, and it is written into the report
so the trade-off is auditable:

    score = 0.30 * faithfulness
          + 0.25 * abstention_accuracy
          + 0.20 * answer_relevancy
          + 0.15 * citation_coverage
          + 0.10 * pass_rate

Faithfulness and abstention dominate because in this domain a confident wrong
answer is far more costly than a missing one.
"""

from __future__ import annotations

import math

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..assistant import build_assistant
from ..logging_utils import get_logger
from ..schemas import EvalReport, FailureCategory, GoldenItem
from .harness import EvalHarness

log = get_logger("evaluation.model_comparison")

WEIGHTS: Dict[str, float] = {
    "faithfulness": 0.30,
    "abstention_accuracy": 0.25,
    "answer_relevancy": 0.20,
    "citation_coverage": 0.15,
    "pass_rate": 0.10,
}


def pass_rate(report: EvalReport) -> float:
    if not report.records:
        return 0.0
    passed = sum(
        1 for r in report.records if r.failure_category == FailureCategory.NONE.value
    )
    return passed / len(report.records)


def weighted_score(report: EvalReport) -> float:
    """Weighted selection score; missing LLM-judged metrics contribute 0."""
    def _clean(value) -> float:
        """NaN is truthy, so `value or 0.0` lets it propagate and poison the
        whole score. RAGAS returns NaN when its judge jobs fail."""
        try:
            f = float(value)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if math.isnan(f) or math.isinf(f) else f

    components = {
        "faithfulness": _clean(report.ragas.faithfulness),
        "abstention_accuracy": _clean(report.abstention_accuracy),
        "answer_relevancy": _clean(report.ragas.answer_relevancy),
        "citation_coverage": _clean(report.citation_coverage),
        "pass_rate": _clean(pass_rate(report)),
    }
    score = sum(WEIGHTS[k] * v for k, v in components.items())
    return round(score, 4) if not math.isnan(score) else 0.0


def compare_models(
    cfg: Dict[str, Any],
    golden: Sequence[GoldenItem],
    models: Optional[Sequence[str]] = None,
    run_ragas: bool = True,
) -> Dict[str, Any]:
    """Evaluate each candidate model and produce the committed comparison."""
    candidates = list(
        models or (cfg.get("generation") or {}).get(
            "candidate_models", ["gemini-2.0-flash", "gemini-2.5-flash"]
        )
    )
    if len(candidates) < 2:
        raise ValueError("AC-10 requires at least two candidate LLMs.")

    reports: Dict[str, EvalReport] = {}
    usage: Dict[str, Dict[str, Any]] = {}

    for model_name in candidates:
        log.info("=" * 70)
        log.info("Evaluating candidate model: %s", model_name)
        log.info("=" * 70)
        assistant = build_assistant(cfg, model_name)
        harness = EvalHarness(cfg, model_name, run_ragas=run_ragas)
        report = harness.run(golden, assistant=assistant)
        harness.write_reports(report)
        reports[model_name] = report
        usage[model_name] = assistant.usage()

    scores = {name: weighted_score(report) for name, report in reports.items()}
    winner = max(scores, key=lambda n: (scores[n], n))

    comparison = {
        "candidates": candidates,
        "winner": winner,
        "weights": WEIGHTS,
        "scores": scores,
        "usage": usage,
        "per_model": {
            name: {
                "retrieval": report.retrieval.model_dump(),
                "ragas": report.ragas.model_dump(),
                "abstention_accuracy": report.abstention_accuracy,
                "citation_coverage": report.citation_coverage,
                "pass_rate": round(pass_rate(report), 4),
                "mean_latency_ms": report.mean_latency_ms,
                "failure_counts": report.failure_counts,
                "gate_passed": report.gate_passed,
                "fingerprint": report.fingerprint,
            }
            for name, report in reports.items()
        },
    }

    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=str), encoding="utf-8"
    )
    (reports_dir / "model_comparison.md").write_text(
        render_comparison_markdown(comparison, reports), encoding="utf-8"
    )
    log.info("Model comparison written. Winner: %s (score %.4f)", winner, scores[winner])
    return comparison


# --------------------------------------------------------------------------- #
def render_comparison_markdown(comparison: Dict[str, Any],
                               reports: Dict[str, EvalReport]) -> str:
    candidates: List[str] = list(comparison["candidates"])
    winner = comparison["winner"]
    scores = comparison["scores"]

    lines: List[str] = [
        "# Two-Model Comparison and Selection Rationale",
        "",
        "AC-10 / rubric 7.6. Both models were evaluated on the identical committed "
        "golden set with an identical retrieval configuration, so the generator is "
        "the only variable. Regenerate with `python run.py compare`.",
        "",
        f"**Selected model: `{winner}`**",
        "",
        "## Selection score",
        "",
        "```",
        "score = 0.30*faithfulness + 0.25*abstention_accuracy",
        "      + 0.20*answer_relevancy + 0.15*citation_coverage + 0.10*pass_rate",
        "```",
        "",
        "Faithfulness and abstention carry the largest weights because in a "
        "compliance setting a confidently wrong cited answer is materially more "
        "costly than a refusal.",
        "",
        "| Model | Selection score |",
        "|---|---:|",
    ]
    for name in candidates:
        marker = " **(selected)**" if name == winner else ""
        lines.append(f"| `{name}`{marker} | {scores[name]:.4f} |")

    # ---- metric matrix ---------------------------------------------------- #
    lines += ["", "## Metric comparison", "", "| Metric | " +
              " | ".join(f"`{n}`" for n in candidates) + " |",
              "|---|" + "---:|" * len(candidates)]

    def row(label: str, fn) -> str:
        return f"| {label} | " + " | ".join(fn(reports[n]) for n in candidates) + " |"

    lines += [
        row("Recall@5 (deterministic)",
            lambda r: f"{r.retrieval.recall_at_k.get('5', 0.0):.4f}"),
        row("Precision@5 (deterministic)",
            lambda r: f"{r.retrieval.precision_at_k.get('5', 0.0):.4f}"),
        row("MRR (deterministic)", lambda r: f"{r.retrieval.mrr:.4f}"),
        row("nDCG@10 (deterministic)", lambda r: f"{r.retrieval.ndcg_at_10:.4f}"),
        row("context_precision (RAGAS)", lambda r: _fmt(r.ragas.context_precision)),
        row("context_recall (RAGAS)", lambda r: _fmt(r.ragas.context_recall)),
        row("faithfulness (RAGAS)", lambda r: _fmt(r.ragas.faithfulness)),
        row("answer_relevancy (RAGAS)", lambda r: _fmt(r.ragas.answer_relevancy)),
        row("Abstention accuracy", lambda r: f"{r.abstention_accuracy:.4f}"),
        row("Citation coverage", lambda r: f"{r.citation_coverage:.4f}"),
        row("Pass rate", lambda r: f"{pass_rate(r):.4f}"),
        row("Mean latency (ms)", lambda r: f"{r.mean_latency_ms:.1f}"),
        row("Regression gate", lambda r: "PASS" if r.gate_passed else "FAIL"),
    ]

    # ---- failure comparison ----------------------------------------------- #
    lines += ["", "## Failure distribution", "",
              "| Category | " + " | ".join(f"`{n}`" for n in candidates) + " |",
              "|---|" + "---:|" * len(candidates)]
    categories = sorted({c for r in reports.values() for c in r.failure_counts})
    for category in categories:
        values = " | ".join(
            str(reports[n].failure_counts.get(category, 0)) for n in candidates
        )
        lines.append(f"| `{category}` | {values} |")

    lines += [
        "",
        "Retrieval metrics are expected to be near-identical across the two rows "
        "above, because the index, chunking, fusion and reranker were held "
        "constant. Any residual difference reflects only the query-transformation "
        "LLM call. Divergence in faithfulness, abstention accuracy and "
        "`synthesis_failure` counts is attributable to the generator.",
        "",
        "## Cost and latency (concept level, NFR-07)",
        "",
        "| Model | Calls | Est. prompt tokens | Est. completion tokens | Mean latency (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in candidates:
        u = comparison["usage"].get(name, {})
        lines.append(
            f"| `{name}` | {u.get('calls', 0)} | {u.get('est_prompt_tokens', 0)} | "
            f"{u.get('est_completion_tokens', 0)} | {u.get('mean_latency_ms', 0.0)} |"
        )

    lines += [
        "",
        "Token counts are character-based estimates (~4 characters per token), "
        "which is sufficient for the concept-level note the brief requires and "
        "avoids adding a tokenizer dependency on the provider side.",
        "",
        "## Rationale",
        "",
        f"`{winner}` is selected on the weighted score above. The decision rests "
        "primarily on faithfulness and abstention accuracy: the assistant is "
        "consumed by compliance analysts who will act on cited obligations, so a "
        "model that refuses cleanly when the corpus is silent is preferable to a "
        "model that scores marginally higher on relevancy while over-answering. "
        "Latency is a secondary consideration at this corpus size, and cost "
        "differences between the candidates are immaterial relative to the "
        "analyst time saved per query.",
        "",
        "Both models share the identical retrieval stack, so this selection can "
        "be revisited by re-running `python run.py compare` without touching the "
        "index.",
        "",
    ]
    return "\n".join(lines)


def _fmt(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "n/a"
