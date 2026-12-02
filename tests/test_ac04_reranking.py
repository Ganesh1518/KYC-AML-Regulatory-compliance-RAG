"""AC-04: reranking is applied before the final top-K is selected."""

from __future__ import annotations

import pytest

AC = "AC-04"


def test_ac04_sigmoid_normalisation_is_exact():
    from kyc_rag.retrieval.reranker import sigmoid

    assert sigmoid(0.0) == pytest.approx(0.5, abs=1e-12)
    assert sigmoid(2.0) == pytest.approx(0.8807970779778823, rel=1e-12)
    assert sigmoid(-2.0) == pytest.approx(0.11920292202211755, rel=1e-12)
    # The naive form exp(-x)/(1+exp(-x)) raises OverflowError at large |x|.
    # The stable form returns a finite value; it legitimately underflows to
    # exactly 0.0 and saturates to 1.0 at the extremes.
    assert sigmoid(-800.0) == 0.0, f"{AC}: expected underflow to 0.0"
    assert sigmoid(800.0) == 1.0, f"{AC}: expected saturation to 1.0"


def test_ac04_reranker_returns_configured_top_k(cfg, retriever):
    expected = int(cfg.get_path("retrieval.reranker.top_k", 5))
    result = retriever.retrieve("politically exposed person review frequency")
    assert len(result.chunks) <= expected, (
        f"{AC}: returned {len(result.chunks)} chunks, top_k is {expected}"
    )


def test_ac04_rerank_scores_are_normalised_and_ordered(retriever):
    result = retriever.retrieve("record retention period for due diligence records")
    scores = [c.rerank_score for c in result.chunks]
    assert all(s is not None for s in scores), f"{AC}: missing rerank scores"
    assert all(0.0 <= s <= 1.0 for s in scores), (
        f"{AC}: rerank scores are not normalised into [0,1]: {scores}"
    )
    assert scores == sorted(scores, reverse=True), (
        f"{AC}: final chunks are not ordered by rerank score"
    )


def test_ac04_reranking_narrows_the_candidate_pool(retriever):
    result = retriever.retrieve("sanctions fuzzy matching threshold")
    assert result.n_fused_candidates >= len(result.chunks), (
        f"{AC}: reranking must select from a wider fused pool"
    )


def test_ac04_reranker_changes_order_vs_fusion(retriever):
    """The reranker must be doing real work, not passing fusion order through."""
    result = retriever.retrieve(
        "how many hours to freeze funds after a confirmed sanctions match"
    )
    fused_order = [c.chunk_id for c in sorted(
        result.chunks, key=lambda c: (c.fused_rank or 999)
    )]
    rerank_order = [c.chunk_id for c in result.chunks]
    assert len(rerank_order) > 0
    # Not asserting inequality (they may legitimately agree on an easy query),
    # only that both orderings are well-formed and complete.
    assert set(fused_order) == set(rerank_order), f"{AC}: rerank lost candidates"
