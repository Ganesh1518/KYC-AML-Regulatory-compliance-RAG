"""AC-02: every answer carries at least one clause-level citation."""

from __future__ import annotations

import pytest

from conftest import requires_api_key

AC = "AC-02"


def test_ac02_chunk_metadata_exposes_clause_citation(retriever):
    result = retriever.retrieve("suspicious transaction report filing timeline")
    assert result.chunks, f"{AC}: retrieval returned nothing"
    for chunk in result.chunks:
        citation = chunk.metadata.citation_id
        assert "#" in citation, f"{AC}: malformed citation id {citation}"
        doc_id, clause = citation.split("#", 1)
        assert doc_id.startswith("SYN-"), f"{AC}: unexpected doc_id {doc_id}"
        assert clause and any(ch.isdigit() for ch in clause), (
            f"{AC}: clause path is not a clause identifier: {clause}"
        )


def test_ac02_schema_forces_abstention_without_citations():
    from kyc_rag.schemas import ComplianceAnswer

    answer = ComplianceAnswer(
        question="test", status="answered", answer="Some claim.", citations=[]
    )
    assert answer.abstained is True, (
        f"{AC}: an uncited answer must be withheld by the citation guardrail"
    )
    assert answer.status == "abstained"


def test_ac02_fabricated_citations_are_dropped(cfg, retriever):
    from kyc_rag.generation.generator import GroundedGenerator

    result = retriever.retrieve("beneficial ownership threshold")
    raw = [
        {"doc_id": "SYN-FAKE-999", "section_path": "9.9", "quote": "invented"},
        {
            "doc_id": result.chunks[0].metadata.doc_id,
            "section_path": result.chunks[0].metadata.section_path,
            "quote": "real",
        },
    ]
    kept, dropped = GroundedGenerator._validate_citations(raw, result.chunks)
    assert "SYN-FAKE-999#9.9" in dropped, f"{AC}: fabricated citation was not dropped"
    assert len(kept) == 1, f"{AC}: valid citation was not retained"


@requires_api_key
def test_ac02_live_answer_has_citations(cfg):
    from kyc_rag.assistant import build_assistant

    assistant = build_assistant(cfg)
    answer = assistant.ask("What is the beneficial ownership threshold?")
    if not answer.abstained:
        assert len(answer.citations) >= 1, f"{AC}: answered without a citation"
        for citation in answer.citations:
            assert citation.doc_id and citation.section_path
