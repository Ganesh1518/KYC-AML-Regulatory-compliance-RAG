"""Deterministic retrieval metrics - pure Python, no model judgment.

The rubric marks several parameters "Deterministic", meaning they are scored in
Python with no LLM in the loop. Every metric here is a closed-form function of
the retrieved citation ids and the committed ground truth, so re-running the
harness on the same index reproduces identical numbers.

DEFINITIONS
-----------
Let R_k be the ordered list of the top-k retrieved citation ids, and G the set
of ground-truth citation ids for a question.

  Hit@k        = 1 if |R_k intersect G| > 0 else 0
                 "did we get at least one right document"

  Recall@k     = |R_k intersect G| / |G|
                 "what fraction of required evidence did we retrieve"

  Precision@k  = |R_k intersect G| / k
                 "what fraction of what we showed was relevant"

  RR           = 1 / rank of the first relevant item, 0 if none
  MRR          = mean of RR over all questions

  DCG@k        = sum over i=1..k of rel_i / log2(i + 1)
  IDCG@k       = DCG of the ideal ordering
  nDCG@k       = DCG@k / IDCG@k

  AP           = (1/|G|) * sum over relevant positions i of Precision@i
  MAP          = mean of AP over all questions

WORKED EXAMPLE
--------------
G = {A, B}, R_5 = [C, A, D, B, E]

  Hit@5       = 1
  Recall@5    = 2/2 = 1.0000
  Precision@5 = 2/5 = 0.4000
  RR          = 1/2 = 0.5000
  DCG@5       = 1/log2(3) + 1/log2(5) = 0.630930 + 0.430677 = 1.061607
  IDCG@5      = 1/log2(2) + 1/log2(3) = 1.000000 + 0.630930 = 1.630930
  nDCG@5      = 1.061607 / 1.630930 = 0.650919
  AP          = (1/2) * (1/2 + 2/4) = (1/2) * (0.5 + 0.5) = 0.500000

Recall matters more than precision before reranking (you cannot rerank evidence
you never fetched); precision matters more after it, because the top-K is what
the generator actually reads.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set

from ..schemas import RetrievalMetrics


# --------------------------------------------------------------------------- #
# Per-question primitives
# --------------------------------------------------------------------------- #
def hit_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0  # nothing required -> vacuously satisfied
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / float(k)


def reciprocal_rank(retrieved: Sequence[str], relevant: Set[str]) -> float:
    for i, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    return sum(
        1.0 / math.log2(i + 1)
        for i, item in enumerate(retrieved[:k], start=1)
        if item in relevant
    )


def ndcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    if ideal <= 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal


def average_precision(retrieved: Sequence[str], relevant: Set[str]) -> float:
    if not relevant:
        return 1.0
    hits = 0
    total = 0.0
    for i, item in enumerate(retrieved, start=1):
        if item in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def compute_retrieval_metrics(
    retrieved_per_question: Sequence[Sequence[str]],
    relevant_per_question: Sequence[Set[str]],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> RetrievalMetrics:
    """Aggregate deterministic retrieval metrics over the whole golden set.

    Questions whose ground truth is empty (out-of-scope abstention cases) are
    excluded from retrieval metrics: measuring "did we retrieve the right
    document" is meaningless when no right document exists. Those cases are
    scored separately by abstention accuracy.
    """
    pairs = [
        (retrieved, relevant)
        for retrieved, relevant in zip(retrieved_per_question, relevant_per_question)
        if relevant
    ]
    n = len(pairs)
    if n == 0:
        return RetrievalMetrics(n_questions=0)

    hits: Dict[str, float] = {}
    recalls: Dict[str, float] = {}
    precisions: Dict[str, float] = {}

    for k in k_values:
        key = str(k)
        hits[key] = round(sum(hit_at_k(r, g, k) for r, g in pairs) / n, 4)
        recalls[key] = round(sum(recall_at_k(r, g, k) for r, g in pairs) / n, 4)
        precisions[key] = round(sum(precision_at_k(r, g, k) for r, g in pairs) / n, 4)

    return RetrievalMetrics(
        n_questions=n,
        hit_rate_at_k=hits,
        recall_at_k=recalls,
        precision_at_k=precisions,
        mrr=round(sum(reciprocal_rank(r, g) for r, g in pairs) / n, 4),
        ndcg_at_10=round(sum(ndcg_at_k(r, g, 10) for r, g in pairs) / n, 4),
        map_score=round(sum(average_precision(r, g) for r, g in pairs) / n, 4),
    )


# --------------------------------------------------------------------------- #
# Answer-level deterministic checks
# --------------------------------------------------------------------------- #
def normalise_number_text(text: str) -> str:
    """Normalise numeric strings so '10,000' == '10000' and '25%' == '25 percent'."""
    if not text:
        return ""
    lowered = text.lower().strip()
    lowered = lowered.replace(",", "").replace("%", " percent")
    lowered = " ".join(lowered.split())
    return lowered


def value_present(expected: str, haystack: str) -> bool:
    """Deterministic substring check for a threshold or timeline value."""
    if not expected:
        return True
    needle = normalise_number_text(expected)
    hay = normalise_number_text(haystack)
    if needle in hay:
        return True
    # Allow the bare numeric core to match, e.g. "7 calendar days" -> "7".
    core = needle.split(" ")[0]
    return bool(core) and core in hay


def citation_precision(answer_citations: Sequence[str], relevant: Set[str]) -> float:
    """Fraction of the answer's citations that are ground truth."""
    if not answer_citations:
        return 0.0
    return len(set(answer_citations) & relevant) / len(set(answer_citations))


def abstention_correct(abstained: bool, should_abstain: bool) -> bool:
    return bool(abstained) == bool(should_abstain)
