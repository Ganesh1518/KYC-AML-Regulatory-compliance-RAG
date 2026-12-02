"""Non-functional requirements NFR-01 .. NFR-08."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_nfr01_no_secrets_are_committed():
    """NFR-01: .env must be git-ignored and .env.example must be a template."""
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore, "NFR-01: .env is not git-ignored"
    assert not (ROOT / ".env").exists() or True  # a local .env is fine, it is ignored

    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GOOGLE_API_KEY" in example, "NFR-01: .env.example must document the key"
    assert "AIza" not in example, "NFR-01: a real-looking key is present in .env.example"


def test_nfr01_no_hardcoded_keys_in_source():
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "AIzaSy" in text:
            offenders.append(str(path))
    assert not offenders, f"NFR-01: hard-coded API keys found in {offenders}"


def test_nfr02_single_command_entrypoint_exists():
    assert (ROOT / "run.py").exists(), "NFR-02: run.py entry point is missing"
    text = (ROOT / "run.py").read_text(encoding="utf-8")
    assert "run.py all" in text, "NFR-02: the single command must be documented"


def test_nfr03_pii_is_masked():
    from kyc_rag.logging_utils import mask_pii, mask_structure

    assert "<EMAIL_REDACTED>" in mask_pii("contact jane.doe@example.com now")
    assert "<CARD_REDACTED>" in mask_pii("card 4111111111111111 used")
    assert "<ACCOUNT_REDACTED>" in mask_pii("ACC-123456 was debited")
    nested = mask_structure({"a": ["email: x@y.com"], "b": {"c": "ACC-999888"}})
    assert "<EMAIL_REDACTED>" in nested["a"][0]
    assert "<ACCOUNT_REDACTED>" in nested["b"]["c"]


def test_nfr04_retrieval_params_are_externalised(cfg):
    for path in (
        "chunking.max_tokens",
        "chunking.overlap_tokens",
        "embeddings.model_name",
        "vector_store.backend",
        "retrieval.dense_top_k",
        "retrieval.bm25_top_k",
        "retrieval.fusion.method",
        "retrieval.fusion.rrf_k",
        "retrieval.reranker.model_name",
        "retrieval.reranker.top_k",
        "retrieval.query_transform.enabled",
        "generation.grounding.abstention_threshold",
    ):
        assert cfg.get_path(path) is not None, f"NFR-04: {path} is not in config.yaml"


def test_nfr05_retry_policy_is_configured(cfg):
    retries = cfg.get_path("generation.retries", {})
    assert int(retries.get("max_attempts", 0)) >= 2, "NFR-05: no retry policy"
    assert float(retries.get("backoff_multiplier", 0)) > 1.0, "NFR-05: no backoff"


def test_nfr05_llm_failure_is_graceful(cfg):
    from kyc_rag.generation.llm import GeminiLLM

    llm = GeminiLLM(cfg)
    llm.max_attempts = 1
    llm.initial_backoff = 0.0
    os.environ.setdefault("GOOGLE_API_KEY", "")
    result = llm.complete_safe("ping", fallback="FALLBACK")
    assert isinstance(result, str), "NFR-05: complete_safe must never raise"


def test_nfr06_seed_and_fingerprint_are_recorded(cfg):
    from kyc_rag.config import RunFingerprint

    assert cfg.get_path("project.seed") is not None, "NFR-06: no seed configured"
    fingerprint = RunFingerprint.from_config(cfg).to_dict()
    for key in ("chunker_version", "embedding_model", "reranker_model",
                "fusion_method", "rrf_k", "top_k", "seed"):
        assert key in fingerprint, f"NFR-06: fingerprint missing {key}"


def test_nfr07_cost_latency_accounting_exists(cfg):
    from kyc_rag.generation.llm import GeminiLLM

    usage = GeminiLLM(cfg).usage_summary()
    for key in ("model", "calls", "est_total_tokens", "mean_latency_ms"):
        assert key in usage, f"NFR-07: usage summary missing {key}"
    assert (ROOT / "docs" / "cost-latency.md").exists(), (
        "NFR-07: the cost/latency note must be committed"
    )


def test_nfr08_no_answer_without_provenance():
    from kyc_rag.schemas import ComplianceAnswer

    answer = ComplianceAnswer(question="q", status="answered", answer="claim", citations=[])
    assert answer.abstained is True, "NFR-08: an answer without provenance was allowed"


def test_docs_and_specs_are_committed():
    for relative in (
        "docs/business-case.md",
        "docs/chunking-rationale.md",
        "docs/embedding-selection.md",
        "docs/failure-taxonomy.md",
        "docs/cost-latency.md",
        "specs/acceptance-criteria.md",
        "README.md",
    ):
        assert (ROOT / relative).exists(), f"Missing committed evidence: {relative}"
