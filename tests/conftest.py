"""Shared pytest fixtures.

Tests are named per Acceptance Criterion so the AC-Traceability Rule is
satisfied by the test suite itself: every AC-NN is referenced by at least one
test. Tests that require a live Gemini key skip cleanly when it is absent, so
the retrieval half of the suite runs offline on any laptop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kyc_rag.config import has_api_key, load_config, set_global_seed  # noqa: E402

requires_api_key = pytest.mark.skipif(
    not has_api_key(), reason="GOOGLE_API_KEY not set; generation tests skipped."
)


@pytest.fixture(scope="session")
def cfg():
    config = load_config()
    set_global_seed(int(config.get_path("project.seed", 42)))
    return config


@pytest.fixture(scope="session")
def corpus_dir(cfg):
    directory = Path(cfg["paths"]["corpus_dir"])
    if not any(directory.glob("*.md")):
        from kyc_rag.corpus.generate_corpus import generate_corpus

        generate_corpus(directory, force=True)
    return directory


@pytest.fixture(scope="session")
def index_dir(cfg, corpus_dir):
    directory = Path(cfg["paths"]["index_dir"])
    if not (directory / "index_info.json").exists():
        pytest.skip("No index built. Run `python run.py ingest` first.")
    return directory


@pytest.fixture(scope="session")
def retriever(cfg, index_dir):
    from kyc_rag.retrieval.pipeline import build_retriever

    return build_retriever(cfg)


@pytest.fixture(scope="session")
def golden(cfg):
    from kyc_rag.evaluation.harness import load_golden_set

    return load_golden_set(cfg["paths"]["golden_set"])
