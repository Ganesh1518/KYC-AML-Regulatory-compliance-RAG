"""AC-06: output is a validated structured object with the required fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import requires_api_key

AC = "AC-06"

REQUIRED_FIELDS = (
    "answer", "citations", "obligation", "confidence", "status", "abstained",
)


def test_ac06_schema_declares_all_required_fields():
    from kyc_rag.schemas import ComplianceAnswer, ObligationDetail

    fields = set(ComplianceAnswer.model_fields)
    for field in REQUIRED_FIELDS:
        assert field in fields, f"{AC}: ComplianceAnswer missing '{field}'"
    obligation_fields = set(ObligationDetail.model_fields)
    for field in ("applicable_rule", "threshold", "timeline", "required_action"):
        assert field in obligation_fields, f"{AC}: ObligationDetail missing '{field}'"


def test_ac06_confidence_is_bounded():
    from kyc_rag.schemas import ComplianceAnswer

    with pytest.raises(ValidationError):
        ComplianceAnswer(question="q", confidence=1.5)
    with pytest.raises(ValidationError):
        ComplianceAnswer(question="q", confidence=-0.1)


def test_ac06_citation_requires_a_clause_identifier():
    from kyc_rag.schemas import Citation

    with pytest.raises(ValidationError):
        Citation(doc_id="SYN-AML-REG-001", section_path="")
    citation = Citation(doc_id="SYN-AML-REG-001", section_path="4.3")
    assert citation.citation_id == "SYN-AML-REG-001#4.3"


def test_ac06_extra_fields_are_rejected():
    from kyc_rag.schemas import ComplianceAnswer

    with pytest.raises(ValidationError):
        ComplianceAnswer(question="q", unexpected_field="x")


def test_ac06_answer_serialises_to_json():
    import json

    from kyc_rag.schemas import Citation, ComplianceAnswer, ObligationDetail

    answer = ComplianceAnswer(
        question="q",
        answer="A must file within 7 calendar days.",
        citations=[Citation(doc_id="SYN-AML-REG-001", section_path="4.3")],
        obligation=ObligationDetail(
            applicable_rule="STR filing", timeline="7 calendar days",
            required_action="File an STR with the FIU",
        ),
        confidence=0.9,
    )
    payload = json.loads(json.dumps(answer.model_dump(), default=str))
    assert payload["citations"][0]["section_path"] == "4.3"
    assert payload["obligation"]["timeline"] == "7 calendar days"
    assert payload["abstained"] is False


def test_ac06_llm_draft_clamps_bad_confidence():
    from kyc_rag.schemas import LLMDraft

    assert LLMDraft(confidence="not a number").confidence == 0.0
    assert LLMDraft(confidence=5).confidence == 1.0


def test_ac06_json_extraction_survives_fences_and_prose():
    from kyc_rag.generation.generator import extract_json

    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go:\n{"a": {"b": 2}}\nHope that helps.') == {"a": {"b": 2}}
    assert extract_json('{"quote": "a } brace inside a string"}') == {
        "quote": "a } brace inside a string"
    }
    assert extract_json("not json at all") is None


@requires_api_key
def test_ac06_live_answer_validates(cfg):
    from kyc_rag.assistant import build_assistant
    from kyc_rag.schemas import ComplianceAnswer

    assistant = build_assistant(cfg)
    answer = assistant.ask("How long must customer due diligence records be retained?")
    assert isinstance(answer, ComplianceAnswer)
    ComplianceAnswer(**answer.model_dump())  # round-trips through validation
