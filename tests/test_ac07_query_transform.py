"""AC-07: query transformation improves retrieval for multi-part questions."""

from __future__ import annotations

AC = "AC-07"

MULTIPART = (
    "What is the STR filing deadline and what is the beneficial ownership "
    "threshold and how often are PEP relationships reviewed?"
)


def test_ac07_multipart_detection():
    from kyc_rag.retrieval.query_transform import is_multipart

    assert is_multipart(MULTIPART) is True
    assert is_multipart("What is the beneficial ownership threshold?") is False


def test_ac07_decomposition_produces_subqueries():
    from kyc_rag.retrieval.query_transform import rule_decompose

    subs = rule_decompose(MULTIPART)
    assert len(subs) >= 2, f"{AC}: multi-part question was not decomposed: {subs}"


def test_ac07_acronym_expansion():
    from kyc_rag.retrieval.query_transform import expand_terms

    terms = expand_terms("What are the STR and PEP rules?")
    joined = " ".join(terms).lower()
    assert "suspicious transaction report" in joined, f"{AC}: STR not expanded"
    assert "politically exposed person" in joined, f"{AC}: PEP not expanded"


def test_ac07_obligation_routing():
    from kyc_rag.retrieval.query_transform import route_obligation

    assert route_obligation("freeze funds after a sanctions match")[0] == "SANCTIONS"
    assert route_obligation("suspicious transaction report filing deadline")[0] == "AML"
    assert route_obligation("beneficial owner identification and verification")[0] == "KYC"
    family, confidence = route_obligation("what is the weather today")
    assert family == "UNKNOWN" and confidence == 0.0


def test_ac07_transformer_runs_without_an_llm(cfg):
    from kyc_rag.retrieval.query_transform import build_query_transformer

    transformer = build_query_transformer(cfg, llm=None)
    result = transformer.transform(MULTIPART)
    assert result.used_llm is False, f"{AC}: deterministic fallback did not run"
    assert result.mode in {"decompose", "rewrite", "expand"}
    assert len(result.all_queries()) >= 2, f"{AC}: no additional query variants issued"


def test_ac07_all_queries_are_deduplicated():
    from kyc_rag.schemas import TransformedQuery

    query = TransformedQuery(
        original="What is X?", rewritten="What is X?", subqueries=["What is X?", "And Y?"]
    )
    assert query.all_queries() == ["What is X?", "And Y?"], (
        f"{AC}: duplicate query variants were not collapsed"
    )


def test_ac07_multipart_retrieval_covers_multiple_documents(retriever):
    result = retriever.retrieve(MULTIPART)
    doc_ids = {c.metadata.doc_id for c in result.chunks}
    assert len(doc_ids) >= 2, (
        f"{AC}: a three-part question retrieved from only {doc_ids}"
    )
