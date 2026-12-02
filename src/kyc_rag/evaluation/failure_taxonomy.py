"""Failure taxonomy (rubric 7.5, 4 marks).

A single end-to-end accuracy number tells you a RAG system is wrong but not
WHERE it is wrong, and the three failure modes have completely different fixes.
This module classifies every failed question into exactly one category using
deterministic rules over committed artefacts.

DECISION PROCEDURE (evaluated in order, first match wins)
--------------------------------------------------------
Let  G = ground-truth citation ids
     R = citation ids of the chunks actually retrieved into the context
     A = citation ids the answer cited

1. SCHEMA_FAILURE      structured output failed validation.
                       FIX: prompt contract, parser, retry policy.

2. ABSTENTION_FAILURE  abstained but should have answered, AND R ∩ G ≠ ∅.
                       Evidence was present and was still refused.
                       FIX: lower the abstention threshold, or loosen the
                       citation guardrail.

3. OVER_ANSWER_FAILURE answered but should have abstained.
                       The most dangerous failure in a compliance setting:
                       a confident, cited, wrong answer.
                       FIX: raise the abstention threshold, strengthen the
                       "insufficient evidence" instruction.

4. RETRIEVAL_FAILURE   R ∩ G = ∅. The correct clause never reached the LLM.
                       No prompt change can fix this.
                       FIX: chunking, embedding model, hybrid weights, top-K,
                       query transformation.

5. GROUNDING_FAILURE   R ∩ G ≠ ∅ but A ∩ G = ∅. The right evidence was in the
                       context and the model cited something else.
                       FIX: grounding prompt, citation validation, reranking
                       order, context length.

6. SYNTHESIS_FAILURE   R ∩ G ≠ ∅ and A ∩ G ≠ ∅ but the extracted threshold or
                       timeline does not match ground truth. Right document,
                       right citation, wrong number read out of it.
                       FIX: extraction prompt, chunk boundaries splitting a
                       number from its unit, a stronger generator model.

Only category 4 is a retrieval-engineering problem. Categories 5 and 6 are
generation problems. Conflating them sends the engineer to the wrong subsystem.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set

from ..schemas import EvalRecord, FailureCategory, GoldenItem
from .metrics import value_present


def classify_failure(
    item: GoldenItem,
    abstained: bool,
    retrieved_ids: Sequence[str],
    answer_citation_ids: Sequence[str],
    answer_text: str,
    schema_valid: bool = True,
) -> tuple[str, str]:
    """Return ``(failure_category, human-readable note)``."""
    ground_truth: Set[str] = set(item.expected_contexts or [])
    retrieved: Set[str] = set(retrieved_ids or [])
    cited: Set[str] = set(answer_citation_ids or [])

    retrieved_hit = bool(retrieved & ground_truth)
    cited_hit = bool(cited & ground_truth)

    # 1. schema ---------------------------------------------------------- #
    if not schema_valid:
        return (
            FailureCategory.SCHEMA_FAILURE.value,
            "Structured output failed Pydantic validation.",
        )

    # 2/3. abstention correctness ---------------------------------------- #
    if item.should_abstain and not abstained:
        return (
            FailureCategory.OVER_ANSWER_FAILURE.value,
            "Answered a question that should have been refused. This is the "
            "highest-severity failure class for a compliance assistant.",
        )
    if not item.should_abstain and abstained:
        if retrieved_hit:
            return (
                FailureCategory.ABSTENTION_FAILURE.value,
                "Correct evidence was retrieved into the context but the system "
                "still refused. Threshold is too conservative.",
            )
        return (
            FailureCategory.RETRIEVAL_FAILURE.value,
            "Abstained because no ground-truth clause was retrieved. The root "
            "cause is retrieval, not the abstention policy.",
        )

    # Correct abstention -> success.
    if item.should_abstain and abstained:
        return FailureCategory.NONE.value, "Correct abstention."

    # 4. retrieval -------------------------------------------------------- #
    if ground_truth and not retrieved_hit:
        return (
            FailureCategory.RETRIEVAL_FAILURE.value,
            f"None of the ground-truth clauses {sorted(ground_truth)} appeared in "
            f"the retrieved context {sorted(retrieved)[:5]}.",
        )

    # 5. grounding -------------------------------------------------------- #
    if ground_truth and retrieved_hit and not cited_hit:
        return (
            FailureCategory.GROUNDING_FAILURE.value,
            f"Ground-truth evidence was in the context but the answer cited "
            f"{sorted(cited)} instead of {sorted(ground_truth)}.",
        )

    # 6. synthesis -------------------------------------------------------- #
    if item.expected_threshold and not value_present(item.expected_threshold, answer_text):
        return (
            FailureCategory.SYNTHESIS_FAILURE.value,
            f"Correct clause cited but the expected threshold "
            f"'{item.expected_threshold}' does not appear in the answer.",
        )
    if item.expected_timeline and not value_present(item.expected_timeline, answer_text):
        return (
            FailureCategory.SYNTHESIS_FAILURE.value,
            f"Correct clause cited but the expected timeline "
            f"'{item.expected_timeline}' does not appear in the answer.",
        )

    return FailureCategory.NONE.value, "Passed all deterministic checks."


def summarise_failures(records: Sequence[EvalRecord]) -> Dict[str, int]:
    """Count records per failure category, including zero-count categories."""
    counts: Dict[str, int] = {c.value: 0 for c in FailureCategory}
    for record in records:
        counts[record.failure_category] = counts.get(record.failure_category, 0) + 1
    return counts


def failure_report_markdown(records: Sequence[EvalRecord],
                            model_name: str = "") -> str:
    """Render the committed failure-taxonomy analysis."""
    counts = summarise_failures(records)
    total = len(records) or 1
    passed = counts.get(FailureCategory.NONE.value, 0)

    lines: List[str] = [
        "# Failure Taxonomy Analysis",
        "",
        f"Model: `{model_name}`  |  Questions: {len(records)}  |  "
        f"Passed: {passed} ({passed / total * 100:.1f}%)",
        "",
        "Failures are classified into exactly one category by deterministic rules "
        "over committed artefacts. See `src/kyc_rag/evaluation/failure_taxonomy.py` "
        "for the decision procedure.",
        "",
        "## Distribution",
        "",
        "| Category | Count | Share | Subsystem to fix |",
        "|---|---:|---:|---|",
    ]

    subsystem = {
        FailureCategory.NONE.value: "-",
        FailureCategory.RETRIEVAL_FAILURE.value: "Retrieval (chunking, embeddings, hybrid weights, top-K)",
        FailureCategory.GROUNDING_FAILURE.value: "Generation (grounding prompt, citation validation)",
        FailureCategory.SYNTHESIS_FAILURE.value: "Generation (extraction prompt, chunk boundaries, model choice)",
        FailureCategory.ABSTENTION_FAILURE.value: "Policy (abstention threshold too high)",
        FailureCategory.OVER_ANSWER_FAILURE.value: "Policy (abstention threshold too low)",
        FailureCategory.SCHEMA_FAILURE.value: "Contract (output schema, parser, retries)",
    }

    for category, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(
            f"| `{category}` | {count} | {count / total * 100:.1f}% | "
            f"{subsystem.get(category, '-')} |"
        )

    failures = [r for r in records if r.failure_category != FailureCategory.NONE.value]
    lines += ["", "## Failing questions", ""]
    if not failures:
        lines.append("No failures recorded on this run.")
    else:
        lines += ["| ID | AC | Category | Note |", "|---|---|---|---|"]
        for record in failures:
            note = record.failure_note.replace("|", "/")[:160]
            lines.append(
                f"| {record.golden_id} | {', '.join(record.ac_refs)} | "
                f"`{record.failure_category}` | {note} |"
            )

    retrieval_failures = counts.get(FailureCategory.RETRIEVAL_FAILURE.value, 0)
    generation_failures = (
        counts.get(FailureCategory.GROUNDING_FAILURE.value, 0)
        + counts.get(FailureCategory.SYNTHESIS_FAILURE.value, 0)
    )
    lines += [
        "",
        "## Interpretation",
        "",
        f"- Retrieval-attributable failures: **{retrieval_failures}**",
        f"- Generation-attributable failures: **{generation_failures}**",
        f"- Policy-attributable failures: **"
        f"{counts.get(FailureCategory.ABSTENTION_FAILURE.value, 0) + counts.get(FailureCategory.OVER_ANSWER_FAILURE.value, 0)}**",
        "",
        "Where retrieval failures dominate, the correct response is to change "
        "chunking, the embedding model, the hybrid weighting or top-K. Prompt "
        "engineering cannot recover evidence that was never placed in the "
        "context. Where grounding or synthesis failures dominate, retrieval is "
        "already sufficient and effort should go to the generation prompt, the "
        "citation guardrail or a stronger generator model.",
        "",
    ]
    return "\n".join(lines)
