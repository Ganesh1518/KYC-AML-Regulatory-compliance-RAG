"""AC-05: the assistant abstains rather than answering unsupported questions."""

from __future__ import annotations

import pytest

from conftest import requires_api_key

AC = "AC-05"

OUT_OF_SCOPE = [
    "What is the GDPR data subject access request response deadline?",
    "What is the minimum capital adequacy ratio under Basel III?",
]


def test_ac05_golden_set_contains_abstention_cases(golden):
    abstain_items = [g for g in golden if g.should_abstain]
    assert len(abstain_items) >= 2, (
        f"{AC}: golden set must contain out-of-scope abstention cases"
    )
    for item in abstain_items:
        assert AC in item.ac_refs, f"{AC}: {item.id} not traced to {AC}"


def test_ac05_abstention_threshold_is_externalised(cfg):
    threshold = cfg.get_path("generation.grounding.abstention_threshold")
    assert threshold is not None, f"{AC}: abstention threshold must live in config"
    assert 0.0 < float(threshold) < 1.0


def test_ac05_out_of_scope_scores_below_in_scope(retriever, cfg):
    """Out-of-scope questions must score materially lower than in-scope ones."""
    in_scope = retriever.retrieve(
        "What is the reporting timeline for a suspicious transaction report?"
    ).top_score()
    out_scores = [retriever.retrieve(q).top_score() for q in OUT_OF_SCOPE]
    assert in_scope > max(out_scores), (
        f"{AC}: in-scope score {in_scope:.4f} did not exceed out-of-scope "
        f"{max(out_scores):.4f}; the abstention gate cannot separate them"
    )


def test_ac05_generator_abstains_on_weak_retrieval(cfg):
    """The score gate must abstain before any LLM call is made."""
    from kyc_rag.generation.generator import GroundedGenerator
    from kyc_rag.schemas import RetrievalResult

    # The LLM is constructed lazily and is never reached: the score gate fires
    # first, so this test needs no API key.
    generator = GroundedGenerator(cfg)
    empty = RetrievalResult(query="unrelated question", chunks=[])
    answer = generator.generate("unrelated question", empty)
    assert answer.abstained is True, f"{AC}: did not abstain on empty retrieval"
    assert answer.citations == []


def test_ac05_committed_refusal_example_exists():
    from kyc_rag.generation.prompts import REFUSAL_EXAMPLE

    assert REFUSAL_EXAMPLE["response"]["sufficient_evidence"] is False
    assert REFUSAL_EXAMPLE["response"]["citations"] == []
    assert REFUSAL_EXAMPLE["response"]["abstention_reason"]


@requires_api_key
@pytest.mark.parametrize("question", OUT_OF_SCOPE)
def test_ac05_live_abstention(cfg, question):
    from kyc_rag.assistant import build_assistant

    assistant = build_assistant(cfg)
    answer = assistant.ask(question)
    assert answer.abstained is True, (
        f"{AC}: answered an out-of-scope question: {answer.answer[:200]}"
    )
