"""Ingestion orchestration: load -> chunk -> embed -> index -> persist.

AC-01: ingestion is re-runnable and idempotent. Chunk ids are a SHA-256 of
``doc_id | clause_id | part_index | text``, so re-running over an unchanged
corpus produces exactly the same ids and the same index. A manifest hash is
written so a repeat run can detect that nothing changed and skip the expensive
embedding step unless ``--force`` is passed.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..logging_utils import get_logger
from ..retrieval.bm25_store import BM25Store
from ..retrieval.vector_store import VectorStore
from ..schemas import Chunk
from .chunker import build_chunker
from .embedder import build_embedder
from .loader import load_corpus

log = get_logger("ingest.indexer")

STATE_FILE = "ingest_state.json"


def _corpus_fingerprint(cfg: Dict[str, Any], chunks: List[Chunk]) -> str:
    """Hash of chunk ids plus the settings that affect the index contents."""
    hasher = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda c: c.chunk_id):
        hasher.update(chunk.chunk_id.encode("utf-8"))
    for key in (
        "chunking.version", "chunking.max_tokens", "chunking.min_tokens",
        "chunking.overlap_tokens", "chunking.contextual_header",
        "embeddings.model_name", "embeddings.normalize",
        "retrieval.bm25.k1", "retrieval.bm25.b",
    ):
        node: Any = cfg
        for part in key.split("."):
            node = (node or {}).get(part) if isinstance(node, dict) else None
        hasher.update(f"{key}={node}".encode("utf-8"))
    return hasher.hexdigest()


def ingest(cfg: Dict[str, Any], force: bool = False,
           show_progress: bool = True) -> Dict[str, Any]:
    """Run the full ingestion pipeline and persist both indexes."""
    started = time.perf_counter()
    corpus_dir = Path(cfg["paths"]["corpus_dir"])
    index_dir = Path(cfg["paths"]["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)

    # 1. load ---------------------------------------------------------------
    docs = load_corpus(corpus_dir)
    if not docs:
        raise RuntimeError(
            f"No documents found in {corpus_dir}. Run `python run.py corpus` first."
        )

    # 2. chunk --------------------------------------------------------------
    chunker = build_chunker(cfg)
    chunks = chunker.chunk_corpus(docs)
    if not chunks:
        raise RuntimeError("Chunking produced no chunks; check the clause_regex.")

    # 3. idempotency check --------------------------------------------------
    fingerprint = _corpus_fingerprint(cfg, chunks)
    state_path = index_dir / STATE_FILE
    if state_path.exists() and not force:
        try:
            previous = json.loads(state_path.read_text(encoding="utf-8"))
            if previous.get("fingerprint") == fingerprint and (
                index_dir / VectorStore.INFO_FILE
            ).exists():
                log.info(
                    "Corpus unchanged (fingerprint %s...). Skipping re-embedding. "
                    "Use --force to rebuild.", fingerprint[:12],
                )
                previous["skipped"] = True
                return previous
        except Exception:  # pragma: no cover
            pass

    # 4. embed --------------------------------------------------------------
    embedder = build_embedder(cfg)
    texts = [c.embed_text for c in chunks]
    log.info("Embedding %d chunks with %s ...", len(texts), embedder.model_name)
    vectors = embedder.embed_passages(texts, show_progress=show_progress)
    if vectors.shape[0] != len(chunks):  # pragma: no cover
        raise RuntimeError("Embedding returned an unexpected number of vectors.")

    # 5. index + persist ----------------------------------------------------
    vs_cfg = cfg.get("vector_store") or {}
    store = VectorStore(
        index_dir,
        dimension=int(vectors.shape[1]),
        backend=str(vs_cfg.get("backend", "faiss")),
        index_type=str(vs_cfg.get("index_type", "FlatIP")),
        collection_name=str(vs_cfg.get("collection_name", "kyc_aml_clauses")),
    )
    store.build(chunks, vectors)
    store.save()

    bm25_cfg = (cfg.get("retrieval") or {}).get("bm25") or {}
    bm25 = BM25Store(index_dir, k1=float(bm25_cfg.get("k1", 1.5)),
                     b=float(bm25_cfg.get("b", 0.75)))
    bm25.build(chunks)
    bm25.save()

    # 6. state / stats ------------------------------------------------------
    token_counts = [c.metadata.token_count for c in chunks]
    families: Dict[str, int] = {}
    doc_types: Dict[str, int] = {}
    for chunk in chunks:
        families[chunk.metadata.regulation_family] = (
            families.get(chunk.metadata.regulation_family, 0) + 1
        )
        doc_types[chunk.metadata.doc_type] = doc_types.get(chunk.metadata.doc_type, 0) + 1

    elapsed = time.perf_counter() - started
    state = {
        "fingerprint": fingerprint,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "embedding_model": embedder.model_name,
        "embedding_dimension": int(vectors.shape[1]),
        "chunker_version": str((cfg.get("chunking") or {}).get("version", "1.2")),
        "chunk_tokens": {
            "min": int(min(token_counts)),
            "mean": round(float(np.mean(token_counts)), 2),
            "median": float(np.median(token_counts)),
            "p95": round(float(np.percentile(token_counts, 95)), 2),
            "max": int(max(token_counts)),
        },
        "chunks_by_family": families,
        "chunks_by_doc_type": doc_types,
        "vector_store_backend": store.backend,
        "index_type": store.index_type,
        "elapsed_seconds": round(elapsed, 2),
        "skipped": False,
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    log.info(
        "Ingestion complete: %d docs -> %d chunks in %.1fs (dim=%d, backend=%s)",
        len(docs), len(chunks), elapsed, vectors.shape[1], store.backend,
    )
    return state
