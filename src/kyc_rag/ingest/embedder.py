"""Local Sentence-Transformers embedding backend.

Rubric 7.2 (embedding selection, 4 marks). The written MTEB-informed rationale
is in ``docs/embedding-selection.md``.

Two implementation details that materially affect retrieval quality:

* ASYMMETRIC INSTRUCTION PREFIXES. BGE and E5 are trained with different
  query-side and passage-side prefixes. Omitting the query prefix silently
  costs several points of nDCG. The prefixes are configured, not hard-coded.
* L2 NORMALISATION. With unit-norm vectors, FAISS inner product is exactly
  cosine similarity, so no separate normalisation step is needed at query time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import resolve_device
from ..logging_utils import get_logger

log = get_logger("ingest.embedder")


class Embedder:
    """Thin, deterministic wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, cfg: Dict[str, Any]):
        emb = (cfg.get("embeddings") or {}) if isinstance(cfg, dict) else {}
        self.model_name: str = str(emb.get("model_name", "BAAI/bge-small-en-v1.5"))
        self.normalize: bool = bool(emb.get("normalize", True))
        self.batch_size: int = int(emb.get("batch_size", 32))
        self.max_seq_length: int = int(emb.get("max_seq_length", 512))
        self.query_instruction: str = str(emb.get("query_instruction", "") or "")
        self.passage_instruction: str = str(emb.get("passage_instruction", "") or "")
        self.device: str = resolve_device(str(emb.get("device", "auto")))
        self._model = None
        self._dimension: Optional[int] = int(emb.get("dimension", 0)) or None

    # -- lazy load so `--help` and offline tests do not download weights ---- #
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("Loading embedding model %s on device=%s",
                     self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            try:
                self._model.max_seq_length = self.max_seq_length
            except Exception:  # pragma: no cover
                pass
            self._dimension = int(self._model.get_sentence_embedding_dimension())
            log.info("Embedding dimension = %d", self._dimension)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            _ = self.model
        return int(self._dimension or 384)

    # -- encoding ---------------------------------------------------------- #
    def _encode(self, texts: Sequence[str], prefix: str, show_progress: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]
        vectors = self.model.encode(
            prepared,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: Sequence[str], show_progress: bool = True) -> np.ndarray:
        return self._encode(texts, self.passage_instruction, show_progress)

    def embed_queries(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self._encode(texts, self.query_instruction, show_progress)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]


class LangChainEmbeddingsAdapter:
    """Adapter exposing :class:`Embedder` through the LangChain ``Embeddings`` API.

    Required because RAGAS expects a LangChain-compatible embeddings object for
    the ``answer_relevancy`` metric. Implemented locally rather than pulling in
    ``langchain-huggingface`` to keep the dependency surface small and stable.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.embed_passages(texts, show_progress=False).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embedder.embed_query(text).tolist()

    # RAGAS may call the async variants.
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        return self.embed_query(text)


def build_embedder(cfg: Dict[str, Any]) -> Embedder:
    return Embedder(cfg)
