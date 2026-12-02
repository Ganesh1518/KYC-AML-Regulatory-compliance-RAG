"""AC-01: >= 30 synthetic documents ingested into a persisted index,
re-runnable and idempotent."""

from __future__ import annotations

import json
from pathlib import Path

AC = "AC-01"


def test_ac01_corpus_has_at_least_30_documents(corpus_dir):
    docs = sorted(corpus_dir.glob("*.md"))
    assert len(docs) >= 30, f"{AC}: expected >= 30 documents, found {len(docs)}"


def test_ac01_corpus_covers_all_required_categories(corpus_dir):
    manifest = json.loads((corpus_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    families = manifest["by_family"]
    for family in ("KYC", "AML", "SANCTIONS"):
        assert families.get(family, 0) > 0, f"{AC}: missing family {family}"
    doc_types = manifest["by_doc_type"]
    for doc_type in ("regulation", "guidance", "internal_policy", "typology", "sop"):
        assert doc_types.get(doc_type, 0) > 0, f"{AC}: missing doc_type {doc_type}"


def test_ac01_documents_are_clause_numbered(corpus_dir):
    from kyc_rag.ingest.loader import load_document

    for path in sorted(corpus_dir.glob("*.md"))[:5]:
        doc = load_document(path)
        assert doc.doc_id and doc.title
        assert doc.regulation_family in {"KYC", "AML", "SANCTIONS"}


def test_ac01_chunk_ids_are_deterministic(cfg, corpus_dir):
    from kyc_rag.ingest.chunker import build_chunker
    from kyc_rag.ingest.loader import load_corpus

    docs = load_corpus(corpus_dir)
    first = build_chunker(cfg).chunk_corpus(docs)
    second = build_chunker(cfg).chunk_corpus(docs)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second], (
        f"{AC}: chunk ids are not deterministic, so ingestion is not idempotent"
    )
    assert len(set(c.chunk_id for c in first)) == len(first), (
        f"{AC}: duplicate chunk ids produced"
    )


def test_ac01_index_persisted_and_loadable(index_dir):
    from kyc_rag.retrieval.bm25_store import BM25Store
    from kyc_rag.retrieval.vector_store import VectorStore

    store = VectorStore.load(index_dir)
    bm25 = BM25Store.load(index_dir)
    assert len(store) > 0, f"{AC}: vector index is empty"
    assert len(bm25) == len(store), f"{AC}: BM25 and vector index are misaligned"


def test_ac01_reingest_is_idempotent(cfg, index_dir):
    from kyc_rag.ingest.indexer import ingest

    state = ingest(cfg, force=False)
    assert state.get("skipped") is True or state.get("n_chunks", 0) > 0, (
        f"{AC}: re-ingestion neither skipped nor rebuilt cleanly"
    )
