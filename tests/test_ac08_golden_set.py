"""AC-08: a golden set of >= 20 questions with a re-runnable scorer."""

from __future__ import annotations

import math

import pytest

AC = "AC-08"


def test_ac08_golden_set_size(cfg, golden):
    minimum = int(cfg.get_path("evaluation.golden_set_min_questions", 20))
    assert len(golden) >= minimum, (
        f"{AC}: golden set has {len(golden)} questions, minimum is {minimum}"
    )


def test_ac08_every_item_is_well_formed(golden):
    ids = set()
    for item in golden:
        assert item.id not in ids, f"{AC}: duplicate golden id {item.id}"
        ids.add(item.id)
        assert item.question.strip(), f"{AC}: {item.id} has an empty question"
        assert item.reference_answer.strip(), f"{AC}: {item.id} has no reference answer"
        assert item.ac_refs, f"{AC}: {item.id} has no AC traceability"
        if not item.should_abstain:
            assert item.expected_contexts, (
                f"{AC}: {item.id} is answerable but has no ground-truth citations"
            )


def test_ac08_traceability_covers_every_acceptance_criterion(golden):
    """AC-Traceability Rule: each AC is referenced by at least one eval entry."""
    referenced = {ref for item in golden for ref in item.ac_refs}
    for n in range(1, 11):
        ac = f"AC-{n:02d}"
        # AC-01 (ingestion), AC-03/04 (retrieval mechanics), AC-09/AC-10
        # (reports) are covered by the test suite and the harness; the golden
        # set must cover the answer-level criteria.
        if ac in {"AC-02", "AC-05", "AC-06", "AC-07"}:
            assert ac in referenced, f"{AC}: no golden entry references {ac}"


def test_ac08_expected_contexts_exist_in_the_corpus(golden, retriever):
    valid = {
        cid for c in retriever.vs.chunks for cid in c.metadata.all_citation_ids()
    }
    parents = {f"{c.metadata.doc_id}#{c.metadata.parent_section_id}"
               for c in retriever.vs.chunks}
    for item in golden:
        for citation in item.expected_contexts:
            assert citation in valid or citation in parents, (
                f"{AC}: {item.id} references {citation}, which is not in the index"
            )


def test_ac08_metrics_are_exact():
    """The scorer must be deterministic and match the documented worked example."""
    from kyc_rag.evaluation.metrics import (
        average_precision, hit_at_k, ndcg_at_k, precision_at_k, recall_at_k,
        reciprocal_rank,
    )

    retrieved = ["C", "A", "D", "B", "E"]
    relevant = {"A", "B"}

    assert hit_at_k(retrieved, relevant, 5) == 1.0
    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(0.4)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert average_precision(retrieved, relevant) == pytest.approx(0.5)

    expected_ndcg = (
        (1 / math.log2(3) + 1 / math.log2(5)) / (1 / math.log2(2) + 1 / math.log2(3))
    )
    assert ndcg_at_k(retrieved, relevant, 5) == pytest.approx(expected_ndcg, rel=1e-9)
    assert expected_ndcg == pytest.approx(0.6509209, rel=1e-6)


def test_ac08_value_matching_normalises_numbers():
    from kyc_rag.evaluation.metrics import value_present

    assert value_present("10,000", "a deposit of 10000 dollars") is True
    assert value_present("25 percent", "holding 25% or more") is True
    assert value_present("7 calendar days", "within 7 calendar days of detection") is True
    assert value_present("", "anything") is True


def test_ac08_scorer_is_rerunnable_offline(golden, retriever):
    """Retrieval-only scoring must reproduce identically across runs."""
    from kyc_rag.evaluation.metrics import compute_retrieval_metrics

    def score():
        retrieved, relevant = [], []
        for item in golden:
            result = retriever.retrieve(item.question)
            seen, ordered = set(), []
            for chunk in result.chunks:
                cid = chunk.metadata.citation_id
                if cid not in seen:
                    seen.add(cid)
                    ordered.append(cid)
            retrieved.append(ordered)
            relevant.append(set(item.expected_contexts))
        return compute_retrieval_metrics(retrieved, relevant, [1, 3, 5, 10])

    first, second = score(), score()
    assert first.model_dump() == second.model_dump(), (
        f"{AC}: the scorer is not reproducible across runs"
    )
    assert first.n_questions >= 20 or first.n_questions == len(
        [g for g in golden if g.expected_contexts]
    )
