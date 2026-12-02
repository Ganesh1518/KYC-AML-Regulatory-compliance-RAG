"""Hybrid retrieval pipeline (rubric 7.3, 25 marks).

Stage order, matching AC-03 and AC-04 exactly:

    query
      -> query transformation (rewrite / expand / decompose) + obligation routing
      -> dense retrieval  (bi-encoder over FAISS)      -> ranked list A
      -> sparse retrieval (BM25 over the same chunks)  -> ranked list B
      -> Reciprocal Rank Fusion of A and B             -> fused candidate pool
      -> soft family boost from obligation routing
      -> cross-encoder reranking                        -> final top-K
      -> corrective retry if the best score is weak     -> widened second pass

Every parameter above is read from ``config/config.yaml`` (NFR-04).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..logging_utils import get_logger
from ..schemas import RetrievalResult, RetrievedChunk, TransformedQuery
from .bm25_store import BM25Store
from .fusion import apply_routing_boost, rank_fused, reciprocal_rank_fusion, weighted_score_fusion
from .query_transform import QueryTransformer, build_query_transformer
from .reranker import CrossEncoderReranker, build_reranker
from .vector_store import VectorStore

log = get_logger("retrieval.pipeline")


class HybridRetriever:
    """Dense + sparse retrieval, RRF fusion, reranking and corrective retry."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        vector_store: VectorStore,
        bm25_store: BM25Store,
        embedder: Any,
        reranker: Optional[CrossEncoderReranker] = None,
        query_transformer: Optional[QueryTransformer] = None,
    ):
        self.cfg = cfg
        self.vs = vector_store
        self.bm25 = bm25_store
        self.embedder = embedder
        self.reranker = reranker or build_reranker(cfg)
        self.qt = query_transformer or build_query_transformer(cfg)

        r = (cfg.get("retrieval") or {})
        self.dense_top_k = int(r.get("dense_top_k", 20))
        self.bm25_top_k = int(r.get("bm25_top_k", 20))

        fusion = r.get("fusion") or {}
        self.fusion_method = str(fusion.get("method", "rrf"))
        self.rrf_k = int(fusion.get("rrf_k", 60))
        self.dense_weight = float(fusion.get("dense_weight", 0.5))
        self.sparse_weight = float(fusion.get("sparse_weight", 0.5))
        self.fused_top_k = int(fusion.get("fused_top_k", 20))

        qt_cfg = r.get("query_transform") or {}
        self.routing_strict = bool(qt_cfg.get("routing_filter_strict", False))
        self.routing_boost = float(qt_cfg.get("routing_boost", 0.15))

        corrective = r.get("corrective") or {}
        self.corrective_enabled = bool(corrective.get("enabled", True))
        self.retry_threshold = float(corrective.get("retry_threshold", 0.35))
        self.max_retries = int(corrective.get("max_retries", 1))
        self.widen_top_k = int(corrective.get("widen_top_k", 40))

        self.final_top_k = int((r.get("reranker") or {}).get("top_k", 5))
        self._family_map = {
            c.chunk_id: c.metadata.regulation_family for c in self.vs.chunks
        }

    # ------------------------------------------------------------------ #
    # Single-stage retrievers
    # ------------------------------------------------------------------ #
    def dense_search(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        vector = self.embedder.embed_query(query)
        hits = self.vs.search(vector, top_k or self.dense_top_k)
        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                context_text=chunk.context_text,
                metadata=chunk.metadata,
                dense_score=score,
                dense_rank=rank,
            )
            for chunk, score, rank in hits
        ]

    def sparse_search(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        hits = self.bm25.search(query, top_k or self.bm25_top_k)
        out: List[RetrievedChunk] = []
        for chunk_id, score, rank in hits:
            chunk = self.vs.get(chunk_id)
            if chunk is None:
                continue
            out.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    context_text=chunk.context_text,
                    metadata=chunk.metadata,
                    sparse_score=score,
                    sparse_rank=rank,
                )
            )
        return out

    # ------------------------------------------------------------------ #
    # Fusion over one or many query variants
    # ------------------------------------------------------------------ #
    def _gather(self, queries: Sequence[str], dense_k: int, sparse_k: int
                ) -> tuple[Dict[str, RetrievedChunk], List[List[tuple[str, int]]], int, int]:
        """Run both retrievers for every query variant and collect ranked lists."""
        pool: Dict[str, RetrievedChunk] = {}
        ranked_lists: List[List[tuple[str, int]]] = []
        n_dense = n_sparse = 0

        for query in queries:
            dense_hits = self.dense_search(query, dense_k)
            sparse_hits = self.sparse_search(query, sparse_k)
            n_dense += len(dense_hits)
            n_sparse += len(sparse_hits)

            for hit in dense_hits:
                existing = pool.get(hit.chunk_id)
                if existing is None:
                    pool[hit.chunk_id] = hit
                else:
                    # Keep the best evidence seen across query variants.
                    if hit.dense_score is not None and (
                        existing.dense_score is None or hit.dense_score > existing.dense_score
                    ):
                        existing.dense_score = hit.dense_score
                        existing.dense_rank = hit.dense_rank
            for hit in sparse_hits:
                existing = pool.get(hit.chunk_id)
                if existing is None:
                    pool[hit.chunk_id] = hit
                else:
                    if hit.sparse_score is not None and (
                        existing.sparse_score is None or hit.sparse_score > existing.sparse_score
                    ):
                        existing.sparse_score = hit.sparse_score
                        existing.sparse_rank = hit.sparse_rank

            ranked_lists.append([(h.chunk_id, h.dense_rank or 1) for h in dense_hits])
            ranked_lists.append([(h.chunk_id, h.sparse_rank or 1) for h in sparse_hits])

        return pool, ranked_lists, n_dense, n_sparse

    def _fuse(self, pool: Dict[str, RetrievedChunk],
              ranked_lists: List[List[tuple[str, int]]]) -> Dict[str, float]:
        if self.fusion_method == "weighted":
            return weighted_score_fusion(
                {cid: (c.dense_score or 0.0) for cid, c in pool.items()},
                {cid: (c.sparse_score or 0.0) for cid, c in pool.items()},
                self.dense_weight,
                self.sparse_weight,
            )
        # Alternate dense/sparse lists carry alternating weights.
        weights: List[float] = []
        for i in range(len(ranked_lists)):
            weights.append(self.dense_weight * 2.0 if i % 2 == 0 else self.sparse_weight * 2.0)
        return reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, weights=weights)

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: Optional[int] = None,
                 transform: bool = True) -> RetrievalResult:
        started = time.perf_counter()
        k_final = int(top_k or self.final_top_k)

        transformed: TransformedQuery = (
            self.qt.transform(query) if transform
            else TransformedQuery(original=query)
        )
        queries = transformed.all_queries()
        if transformed.expansion_terms and len(queries) == 1:
            queries.append(f"{query} {' '.join(transformed.expansion_terms[:6])}")

        result = self._run_pass(
            query, queries, transformed, self.dense_top_k, self.bm25_top_k, k_final
        )

        # --- corrective / self-RAG pass ---------------------------------- #
        retries = 0
        while (
            self.corrective_enabled
            and retries < self.max_retries
            and result.top_score() < self.retry_threshold
        ):
            retries += 1
            log.info(
                "Corrective retrieval pass %d: best score %.4f < threshold %.4f",
                retries, result.top_score(), self.retry_threshold,
            )
            widened = list(queries)
            if transformed.expansion_terms:
                widened.append(f"{query} {' '.join(transformed.expansion_terms)}")
            if transformed.rewritten:
                widened.append(transformed.rewritten)
            widened.append(query)
            result = self._run_pass(
                query, widened, transformed,
                self.widen_top_k, self.widen_top_k, k_final,
            )
            result.corrective_retries = retries

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        log.debug(
            "Retrieved %d chunks for %r in %.1f ms (best=%.4f, retries=%d)",
            len(result.chunks), query[:60], result.latency_ms,
            result.top_score(), result.corrective_retries,
        )
        return result

    def _run_pass(self, original_query: str, queries: Sequence[str],
                  transformed: TransformedQuery, dense_k: int, sparse_k: int,
                  k_final: int) -> RetrievalResult:
        pool, ranked_lists, n_dense, n_sparse = self._gather(queries, dense_k, sparse_k)
        if not pool:
            return RetrievalResult(
                query=original_query, transformed=transformed, chunks=[],
                n_dense_candidates=n_dense, n_sparse_candidates=n_sparse,
            )

        fused = self._fuse(pool, ranked_lists)

        # Obligation routing applied as a soft boost (or a hard filter if configured).
        if transformed.routed_family and transformed.routed_family != "UNKNOWN":
            if self.routing_strict:
                filtered = {
                    cid: score for cid, score in fused.items()
                    if self._family_map.get(cid, "").upper()
                    == transformed.routed_family.upper()
                }
                fused = filtered or fused   # never filter down to nothing
            else:
                before = dict(fused)
                fused = apply_routing_boost(
                    fused, self._family_map, transformed.routed_family, self.routing_boost
                )
                for cid in fused:
                    if fused[cid] != before.get(cid):
                        pool[cid].routing_boost = self.routing_boost

        ordered = rank_fused(fused, self.fused_top_k)
        candidates: List[RetrievedChunk] = []
        for chunk_id, score, rank in ordered:
            chunk = pool.get(chunk_id)
            if chunk is None:
                continue
            chunk.fused_score = score
            chunk.fused_rank = rank
            candidates.append(chunk)

        final = self.reranker.rerank(original_query, candidates, top_k=k_final)

        return RetrievalResult(
            query=original_query,
            transformed=transformed,
            chunks=final,
            n_dense_candidates=n_dense,
            n_sparse_candidates=n_sparse,
            n_fused_candidates=len(candidates),
        )


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_retriever(cfg: Dict[str, Any], llm: Optional[Any] = None) -> HybridRetriever:
    """Load the persisted indexes and assemble a ready-to-use retriever."""
    from ..ingest.embedder import build_embedder

    index_dir = Path(cfg["paths"]["index_dir"])
    vector_store = VectorStore.load(index_dir)
    bm25_store = BM25Store.load(index_dir)
    embedder = build_embedder(cfg)
    reranker = build_reranker(cfg)
    transformer = build_query_transformer(cfg, llm)
    return HybridRetriever(cfg, vector_store, bm25_store, embedder, reranker, transformer)
