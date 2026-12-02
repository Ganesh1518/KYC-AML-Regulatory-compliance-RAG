"""Re-runnable, deterministic evaluation harness (rubric 7.5 / AC-08, AC-09).

Run:  python run.py eval
Every artefact it writes lands in ``reports/`` and is committed, satisfying the
Evidence-in-Repo Rule.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..assistant import ComplianceAssistant, build_assistant
from ..config import RunFingerprint, has_api_key, set_global_seed
from ..logging_utils import get_logger
from ..schemas import (
    ComplianceAnswer,
    EvalRecord,
    EvalReport,
    FailureCategory,
    GoldenItem,
    RagasMetrics,
)
from .failure_taxonomy import classify_failure, failure_report_markdown, summarise_failures
from .metrics import (
    abstention_correct,
    citation_precision,
    compute_retrieval_metrics,
    recall_at_k,
    reciprocal_rank,
    value_present,
)
from .ragas_eval import compute_ragas_metrics

log = get_logger("evaluation.harness")


# --------------------------------------------------------------------------- #
# Golden set loading
# --------------------------------------------------------------------------- #
def load_golden_set(path: str | Path) -> List[GoldenItem]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Golden set not found: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    items = payload.get("items", payload if isinstance(payload, list) else [])
    golden = [GoldenItem(**item) for item in items]
    log.info("Loaded golden set: %d questions from %s", len(golden), file_path)
    return golden


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
class EvalHarness:
    """Runs the golden set through the assistant and writes committed reports."""

    def __init__(self, cfg: Dict[str, Any], model_name: Optional[str] = None,
                 run_ragas: bool = True):
        self.cfg = cfg
        self.model_name = str(
            model_name or (cfg.get("generation") or {}).get("primary_model", "gemini-2.0-flash")
        )
        self.run_ragas = bool(run_ragas and has_api_key())
        self.k_values = list(
            (cfg.get("evaluation") or {}).get("retrieval_k_values", [1, 3, 5, 10])
        )
        self.reports_dir = Path(cfg["paths"]["reports_dir"])
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        set_global_seed(int((cfg.get("project") or {}).get("seed", 42)))

    # ------------------------------------------------------------------ #
    def run(self, golden: Sequence[GoldenItem],
            assistant: Optional[ComplianceAssistant] = None) -> EvalReport:
        assistant = assistant or build_assistant(self.cfg, self.model_name)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        started = time.perf_counter()

        records: List[EvalRecord] = []
        retrieved_lists: List[List[str]] = []
        relevant_sets: List[set] = []
        answers: List[ComplianceAnswer] = []

        for i, item in enumerate(golden, start=1):
            log.info("[%d/%d] %s: %s", i, len(golden), item.id, item.question[:70])
            answer = assistant.ask(item.question)
            answers.append(answer)

            retrieved_ids = self._retrieved_citation_ids(assistant, answer)
            ground_truth = set(item.expected_contexts or [])
            retrieved_lists.append(retrieved_ids)
            relevant_sets.append(ground_truth)

            answer_citations = answer.citation_ids()
            category, note = classify_failure(
                item=item,
                abstained=answer.abstained,
                retrieved_ids=retrieved_ids,
                answer_citation_ids=answer_citations,
                answer_text=answer.answer,
                schema_valid=True,   # Pydantic validated at construction
            )

            records.append(
                EvalRecord(
                    golden_id=item.id,
                    question=item.question,
                    ac_refs=item.ac_refs,
                    answer=answer.answer,
                    abstained=answer.abstained,
                    should_abstain=item.should_abstain,
                    abstention_correct=abstention_correct(
                        answer.abstained, item.should_abstain
                    ),
                    retrieved_citation_ids=retrieved_ids,
                    answer_citation_ids=answer_citations,
                    expected_contexts=list(ground_truth),
                    contexts=answer.contexts,
                    reference_answer=item.reference_answer,
                    hit_at_5=bool(set(retrieved_ids[:5]) & ground_truth),
                    recall_at_5=round(recall_at_k(retrieved_ids, ground_truth, 5), 4),
                    reciprocal_rank=round(reciprocal_rank(retrieved_ids, ground_truth), 4),
                    citation_precision=round(
                        citation_precision(answer_citations, ground_truth), 4
                    ),
                    threshold_match=(
                        value_present(item.expected_threshold, answer.answer)
                        if item.expected_threshold else None
                    ),
                    timeline_match=(
                        value_present(item.expected_timeline, answer.answer)
                        if item.expected_timeline else None
                    ),
                    failure_category=category,
                    failure_note=note,
                    latency_ms=answer.latency_ms,
                    model_name=answer.model_name or self.model_name,
                )
            )

        # ---- aggregate ---------------------------------------------------- #
        retrieval_metrics = compute_retrieval_metrics(
            retrieved_lists, relevant_sets, self.k_values
        )
        abstention_acc = (
            sum(1 for r in records if r.abstention_correct) / len(records)
            if records else 0.0
        )
        answered = [r for r in records if not r.abstained]
        citation_coverage = (
            sum(1 for r in answered if r.answer_citation_ids) / len(answered)
            if answered else 1.0
        )
        mean_latency = (
            sum(r.latency_ms for r in records) / len(records) if records else 0.0
        )

        # ---- RAGAS -------------------------------------------------------- #
        if self.run_ragas:
            log.info("Computing RAGAS metrics (judge = Gemini)...")
            ragas = compute_ragas_metrics(
                questions=[r.question for r in records],
                answers=[r.answer for r in records],
                contexts=[r.contexts for r in records],
                references=[r.reference_answer for r in records],
                cfg=self.cfg,
            )
        else:
            ragas = RagasMetrics(
                computed=False,
                error="Skipped: GOOGLE_API_KEY not set or --no-ragas passed.",
            )

        report = EvalReport(
            model_name=self.model_name,
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            fingerprint=RunFingerprint.from_config(self.cfg, self.model_name).to_dict(),
            n_questions=len(records),
            retrieval=retrieval_metrics,
            ragas=ragas,
            abstention_accuracy=round(abstention_acc, 4),
            citation_coverage=round(citation_coverage, 4),
            mean_latency_ms=round(mean_latency, 1),
            failure_counts=summarise_failures(records),
            records=records,
        )

        gate_passed, breaches = check_regression_gate(self.cfg, report)
        report.gate_passed = gate_passed
        report.gate_breaches = breaches

        elapsed = time.perf_counter() - started
        log.info("Evaluation complete in %.1fs. Gate passed: %s", elapsed, gate_passed)
        return report

    # ------------------------------------------------------------------ #
    @staticmethod
    def _retrieved_citation_ids(assistant: ComplianceAssistant,
                                answer: ComplianceAnswer) -> List[str]:
        """Map retrieved chunk ids back to ``DOC#clause`` citation ids, in order."""
        out: List[str] = []
        seen: set[str] = set()
        for chunk_id in answer.retrieved_chunk_ids:
            chunk = assistant.retriever.vs.get(chunk_id)
            if chunk is None:
                continue
            # A chunk that absorbed a sub-minimum sibling physically contains
            # that clause's text, so it counts as having retrieved it.
            for citation in chunk.metadata.all_citation_ids():
                if citation not in seen:
                    seen.add(citation)
                    out.append(citation)
        return out

    # ------------------------------------------------------------------ #
    def write_reports(self, report: EvalReport) -> Dict[str, str]:
        """Write every committed evidence artefact for this run."""
        slug = report.model_name.replace("/", "-").replace(".", "-")
        paths: Dict[str, str] = {}

        # 1. full JSON report ---------------------------------------------- #
        json_path = self.reports_dir / f"eval_report_{slug}.json"
        json_path.write_text(
            json.dumps(report.model_dump(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        paths["json"] = str(json_path)

        # 2. human-readable metric report ---------------------------------- #
        md_path = self.reports_dir / f"metrics_report_{slug}.md"
        md_path.write_text(render_metrics_markdown(report), encoding="utf-8")
        paths["markdown"] = str(md_path)

        # 3. failure taxonomy ---------------------------------------------- #
        fail_path = self.reports_dir / f"failure_taxonomy_{slug}.md"
        fail_path.write_text(
            failure_report_markdown(report.records, report.model_name), encoding="utf-8"
        )
        paths["failures"] = str(fail_path)

        # 4. sample answers demonstrating provenance ------------------------ #
        samples = self.reports_dir / f"sample_answers_{slug}.md"
        samples.write_text(render_sample_answers(report), encoding="utf-8")
        paths["samples"] = str(samples)

        # 5. per-question CSV ---------------------------------------------- #
        csv_path = self.reports_dir / f"eval_records_{slug}.csv"
        csv_path.write_text(render_records_csv(report), encoding="utf-8")
        paths["csv"] = str(csv_path)

        log.info("Reports written: %s", ", ".join(paths.values()))
        return paths


# --------------------------------------------------------------------------- #
# Retrieval-regression gate (good-to-have)
# --------------------------------------------------------------------------- #
def check_regression_gate(cfg: Dict[str, Any], report: EvalReport
                          ) -> tuple[bool, List[str]]:
    """Fail the run when any committed quality threshold is breached."""
    gate = ((cfg.get("evaluation") or {}).get("regression_gate") or {})
    if not gate.get("enabled", True):
        return True, []

    thresholds: Dict[str, float] = gate.get("thresholds") or {}
    breaches: List[str] = []

    observed: Dict[str, Optional[float]] = {
        "recall_at_5": report.retrieval.recall_at_k.get("5"),
        "context_precision": report.ragas.context_precision,
        "context_recall": report.ragas.context_recall,
        "faithfulness": report.ragas.faithfulness,
        "answer_relevancy": report.ragas.answer_relevancy,
        "abstention_accuracy": report.abstention_accuracy,
    }

    for metric, minimum in thresholds.items():
        value = observed.get(metric)
        if value is None:
            continue  # not computed on this run -> not a breach
        if float(value) < float(minimum):
            breaches.append(
                f"{metric}={float(value):.4f} < threshold {float(minimum):.4f}"
            )

    return (len(breaches) == 0), breaches


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def render_metrics_markdown(report: EvalReport) -> str:
    r = report.retrieval
    g = report.ragas
    lines: List[str] = [
        f"# RAG Evaluation Report - `{report.model_name}`",
        "",
        f"- Run id: `{report.run_id}`",
        f"- Timestamp: {report.timestamp}",
        f"- Questions: {report.n_questions}",
        f"- Regression gate: **{'PASSED' if report.gate_passed else 'FAILED'}**",
        "",
        "## Run fingerprint (reproducibility)",
        "",
        "| Setting | Value |",
        "|---|---|",
    ]
    for key, value in report.fingerprint.items():
        lines.append(f"| {key} | `{value}` |")

    lines += [
        "",
        "## Deterministic retrieval metrics",
        "",
        "Computed in pure Python from committed ground truth. No model judgment.",
        f"Scored over {r.n_questions} questions with non-empty ground truth "
        "(out-of-scope abstention cases are excluded and scored separately).",
        "",
        "| k | Hit@k | Recall@k | Precision@k |",
        "|---:|---:|---:|---:|",
    ]
    for k in sorted(r.recall_at_k.keys(), key=lambda x: int(x)):
        lines.append(
            f"| {k} | {r.hit_rate_at_k.get(k, 0.0):.4f} | "
            f"{r.recall_at_k.get(k, 0.0):.4f} | {r.precision_at_k.get(k, 0.0):.4f} |"
        )

    lines += [
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| MRR | {r.mrr:.4f} |",
        f"| nDCG@10 | {r.ndcg_at_10:.4f} |",
        f"| MAP | {r.map_score:.4f} |",
        f"| Abstention accuracy | {report.abstention_accuracy:.4f} |",
        f"| Citation coverage | {report.citation_coverage:.4f} |",
        f"| Mean latency (ms) | {report.mean_latency_ms:.1f} |",
        "",
        "## RAGAS metrics",
        "",
    ]
    if g.computed:
        lines += [
            "Judge LLM: Gemini. LLM-judged and therefore not bit-for-bit "
            "reproducible; the deterministic table above is the reproducible layer.",
            "",
            "| Metric | Value | Measures |",
            "|---|---:|---|",
            f"| context_precision | {_fmt(g.context_precision)} | Retrieval - rank-weighted relevance of contexts |",
            f"| context_recall | {_fmt(g.context_recall)} | Retrieval - coverage of the reference answer |",
            f"| faithfulness | {_fmt(g.faithfulness)} | Generation - claims entailed by the context |",
            f"| answer_relevancy | {_fmt(g.answer_relevancy)} | Generation - answer addresses the question |",
        ]
    else:
        lines.append(f"Not computed. Reason: `{g.error}`")

    lines += ["", "## Failure distribution", "", "| Category | Count |", "|---|---:|"]
    for category, count in sorted(report.failure_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{category}` | {count} |")

    lines += ["", "## Regression gate", ""]
    if report.gate_passed:
        lines.append("All configured thresholds met.")
    else:
        lines.append("**Breached thresholds:**")
        lines.append("")
        for breach in report.gate_breaches:
            lines.append(f"- {breach}")

    lines += [
        "",
        "## Per-question results",
        "",
        "| ID | AC | Abstain (exp/act) | Hit@5 | Recall@5 | RR | Cite prec. | Failure |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for record in report.records:
        lines.append(
            f"| {record.golden_id} | {', '.join(record.ac_refs)} | "
            f"{'Y' if record.should_abstain else 'N'}/"
            f"{'Y' if record.abstained else 'N'} | "
            f"{'1' if record.hit_at_5 else '0'} | {record.recall_at_5:.2f} | "
            f"{record.reciprocal_rank:.2f} | {record.citation_precision:.2f} | "
            f"`{record.failure_category}` |"
        )

    lines += [
        "",
        "---",
        "",
        "Regenerate with: `python run.py eval`",
        "",
    ]
    return "\n".join(lines)


def render_sample_answers(report: EvalReport, limit: int = 6) -> str:
    """Committed sample outputs demonstrating provenance (rubric 7.4)."""
    lines: List[str] = [
        f"# Sample Answers - `{report.model_name}`",
        "",
        "Committed outputs demonstrating clause-level provenance and the "
        "abstention path. Generated by `python run.py eval`.",
        "",
    ]
    answered = [r for r in report.records if not r.abstained][: limit - 2]
    abstained = [r for r in report.records if r.abstained][:2]

    for record in answered + abstained:
        lines += [
            f"## {record.golden_id} - {record.question}",
            "",
            f"**Acceptance criteria:** {', '.join(record.ac_refs)}",
            "",
        ]
        if record.abstained:
            lines += [
                "**Status:** ABSTAINED (this is the expected behaviour for an "
                "out-of-scope or unsupported question)",
                "",
                f"> {record.answer or '(no answer text; see abstention reason in the JSON report)'}",
                "",
            ]
        else:
            lines += ["**Answer:**", "", record.answer, ""]
        lines += [
            f"**Citations:** {', '.join(record.answer_citation_ids) or '(none)'}",
            "",
            f"**Expected clauses:** {', '.join(record.expected_contexts) or '(none - abstention case)'}",
            "",
            f"**Recall@5:** {record.recall_at_5:.2f} | "
            f"**Citation precision:** {record.citation_precision:.2f} | "
            f"**Classification:** `{record.failure_category}`",
            "",
            "---",
            "",
        ]
    return "\n".join(lines)


def render_records_csv(report: EvalReport) -> str:
    header = (
        "golden_id,ac_refs,should_abstain,abstained,abstention_correct,hit_at_5,"
        "recall_at_5,reciprocal_rank,citation_precision,threshold_match,"
        "timeline_match,failure_category,latency_ms\n"
    )
    rows = [
        f"{r.golden_id},\"{' '.join(r.ac_refs)}\",{r.should_abstain},{r.abstained},"
        f"{r.abstention_correct},{r.hit_at_5},{r.recall_at_5:.4f},"
        f"{r.reciprocal_rank:.4f},{r.citation_precision:.4f},{r.threshold_match},"
        f"{r.timeline_match},{r.failure_category},{r.latency_ms:.1f}"
        for r in report.records
    ]
    return header + "\n".join(rows) + "\n"


def _fmt(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "n/a"
