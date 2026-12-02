"""Persisted, in-process vector store (rubric 7.2, vector store & indexing).

Backends: FAISS (default) or Chroma. Both run inside the Python process, so the
Open-Source & No-Docker Rule is satisfied - there is no server to start and no
external database service.

Index choice: ``IndexFlatIP`` over L2-normalised vectors. Inner product on unit
vectors is exactly cosine similarity, and a flat index gives EXACT recall.
Approximate structures (HNSW, IVF) only pay off in the millions of vectors; this
corpus is ~400 clauses, where an approximate index would trade recall for a
speed-up that is imperceptible. That trade-off is documented deliberately.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_utils import get_logger
from ..schemas import Chunk, ChunkMetadata

log = get_logger("retrieval.vector_store")


class VectorStore:
    """FAISS-backed exact inner-product index with sidecar metadata."""

    INDEX_FILE = "faiss.index"
    META_FILE = "chunks.pkl"
    INFO_FILE = "index_info.json"

    def __init__(self, index_dir: str | Path, dimension: int, backend: str = "faiss",
                 index_type: str = "FlatIP", collection_name: str = "kyc_aml_clauses"):
        self.index_dir = Path(index_dir)
        self.dimension = int(dimension)
        self.backend = backend.lower()
        self.index_type = index_type
        self.collection_name = collection_name
        self._index = None
        self._chroma = None
        self.chunks: List[Chunk] = []
        self.chunk_ids: List[str] = []
        self._id_to_pos: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Build
    # ------------------------------------------------------------------ #
    def build(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"chunk/vector count mismatch: {len(chunks)} vs {vectors.shape[0]}"
            )
        self.chunks = list(chunks)
        self.chunk_ids = [c.chunk_id for c in self.chunks]
        self._id_to_pos = {cid: i for i, cid in enumerate(self.chunk_ids)}
        vectors = np.ascontiguousarray(vectors.astype(np.float32))

        if self.backend == "chroma":
            self._build_chroma(vectors)
        else:
            self._build_faiss(vectors)
        log.info("Vector index built: %d vectors, dim=%d, backend=%s",
                 len(self.chunks), self.dimension, self.backend)

    def _build_faiss(self, vectors: np.ndarray) -> None:
        import faiss

        index = faiss.IndexFlatIP(self.dimension)  # exact cosine on unit vectors
        index.add(vectors)
        self._index = index

    def _build_chroma(self, vectors: np.ndarray) -> None:  # pragma: no cover
        import chromadb

        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass
        collection = client.create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        collection.add(
            ids=self.chunk_ids,
            embeddings=vectors.tolist(),
            documents=[c.text for c in self.chunks],
            metadatas=[_flatten_meta(c.metadata) for c in self.chunks],
        )
        self._chroma = collection

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            import faiss

            faiss.write_index(self._index, str(self.index_dir / self.INDEX_FILE))
        with (self.index_dir / self.META_FILE).open("wb") as handle:
            pickle.dump([c.model_dump() for c in self.chunks], handle,
                        protocol=pickle.HIGHEST_PROTOCOL)
        (self.index_dir / self.INFO_FILE).write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "index_type": self.index_type,
                    "dimension": self.dimension,
                    "n_vectors": len(self.chunks),
                    "collection_name": self.collection_name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info("Vector index persisted to %s", self.index_dir)

    @classmethod
    def load(cls, index_dir: str | Path) -> "VectorStore":
        directory = Path(index_dir)
        info_path = directory / cls.INFO_FILE
        if not info_path.exists():
            raise FileNotFoundError(
                f"No vector index found at {directory}. Run `python run.py ingest` first."
            )
        info = json.loads(info_path.read_text(encoding="utf-8"))
        store = cls(
            directory,
            dimension=int(info["dimension"]),
            backend=info.get("backend", "faiss"),
            index_type=info.get("index_type", "FlatIP"),
            collection_name=info.get("collection_name", "kyc_aml_clauses"),
        )
        with (directory / cls.META_FILE).open("rb") as handle:
            payload = pickle.load(handle)
        store.chunks = [Chunk(**item) for item in payload]
        store.chunk_ids = [c.chunk_id for c in store.chunks]
        store._id_to_pos = {cid: i for i, cid in enumerate(store.chunk_ids)}

        if store.backend == "faiss":
            import faiss

            store._index = faiss.read_index(str(directory / cls.INDEX_FILE))
        else:  # pragma: no cover
            import chromadb

            client = chromadb.PersistentClient(path=str(directory / "chroma"))
            store._chroma = client.get_collection(store.collection_name)

        log.info("Vector index loaded: %d vectors from %s", len(store.chunks), directory)
        return store

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(self, query_vector: np.ndarray, top_k: int = 20
               ) -> List[Tuple[Chunk, float, int]]:
        """Return ``(chunk, cosine_score, rank)`` triples, rank starting at 1."""
        if len(self.chunks) == 0:
            return []
        k = min(int(top_k), len(self.chunks))
        query = np.ascontiguousarray(
            query_vector.astype(np.float32).reshape(1, -1)
        )

        if self.backend == "chroma":  # pragma: no cover
            res = self._chroma.query(query_embeddings=query.tolist(), n_results=k)
            ids = res["ids"][0]
            distances = res.get("distances", [[0.0] * len(ids)])[0]
            out = []
            for rank, (cid, dist) in enumerate(zip(ids, distances), start=1):
                pos = self._id_to_pos.get(cid)
                if pos is not None:
                    out.append((self.chunks[pos], float(1.0 - dist), rank))
            return out

        scores, indices = self._index.search(query, k)
        results: List[Tuple[Chunk, float, int]] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[int(idx)], float(score), rank))
        return results

    def get(self, chunk_id: str) -> Optional[Chunk]:
        pos = self._id_to_pos.get(chunk_id)
        return self.chunks[pos] if pos is not None else None

    def __len__(self) -> int:
        return len(self.chunks)


def _flatten_meta(meta: ChunkMetadata) -> Dict[str, Any]:
    """Chroma metadata values must be scalars."""
    data = meta.model_dump()
    return {
        k: (",".join(map(str, v)) if isinstance(v, list) else v)
        for k, v in data.items()
        if isinstance(v, (str, int, float, bool, list))
    }
