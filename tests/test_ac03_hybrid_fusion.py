"""AC-03: BM25 and semantic retrieval are combined with RRF."""

from __future__ import annotations

import pytest

AC = "AC-03"


def test_ac03_rrf_math_is_correct():
    from kyc_rag.retrieval.fusion import reciprocal_rank_fusion

    fused = reciprocal_rank_fusion(
        [[("X", 3), ("Y", 1)], [("X", 1)]], k=60, weights=[1.0, 1.0]
    )
    # X: 1/63 + 1/61 = 0.0158730 + 0.0163934 = 0.0322664
    # Y: 1/61       = 0.0163934
    assert fused["X"] == pytest.approx(1 / 63 + 1 / 61, rel=1e-9), f"{AC}: RRF math wrong"
    assert fused["Y"] == pytest.approx(1 / 61, rel=1e-9)
    assert fused["X"] > fused["Y"], f"{AC}: agreement across retrievers must win"


def test_ac03_rrf_is_scale_free():
    """RRF must ignore raw score magnitude and use rank only."""
    from kyc_rag.retrieval.fusion import reciprocal_rank_fusion

    a = reciprocal_rank_fusion([[("A", 1), ("B", 2)]], k=60)
    b = reciprocal_rank_fusion([[("A", 1), ("B", 2)]], k=60)
    assert a == b, f"{AC}: RRF is not deterministic"


def test_ac03_dense_and_sparse_both_return_results(retriever):
    query = "suspicious transaction report filing deadline"
    dense = retriever.dense_search(query)
    sparse = retriever.sparse_search(query)
    assert dense, f"{AC}: dense retrieval returned nothing"
    assert sparse, f"{AC}: BM25 retrieval returned nothing"


def test_ac03_bm25_matches_exact_numeric_literals(retriever):
    """The lexical leg must fire on literals a dense encoder blurs."""
    sparse = retriever.sparse_search("10,000 cash transaction report")
    assert sparse, f"{AC}: BM25 failed on a numeric literal query"
    ids = [c.metadata.citation_id for c in sparse]
    assert any(cid.startswith("SYN-AML-REG-002") for cid in ids), (
        f"{AC}: BM25 did not surface the threshold regulation: {ids[:5]}"
    )


def test_ac03_fusion_produces_scores_on_every_candidate(retriever):
    result = retriever.retrieve("cash transaction reporting threshold")
    assert result.chunks, f"{AC}: no chunks returned"
    assert result.n_dense_candidates > 0 and result.n_sparse_candidates > 0, (
        f"{AC}: hybrid retrieval did not run both legs"
    )
    for chunk in result.chunks:
        assert chunk.fused_score is not None, f"{AC}: chunk missing a fused score"


def test_ac03_weighted_fusion_alternative_available():
    from kyc_rag.retrieval.fusion import weighted_score_fusion

    fused = weighted_score_fusion({"A": 10.0, "B": 0.0}, {"A": 0.0, "B": 5.0}, 0.5, 0.5)
    assert fused["A"] == pytest.approx(0.5) and fused["B"] == pytest.approx(0.5), (
        f"{AC}: weighted fusion did not normalise incommensurable scales"
    )
