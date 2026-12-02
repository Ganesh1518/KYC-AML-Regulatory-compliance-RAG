"""BM25 lexical index (rubric 7.3, hybrid search).

Why lexical retrieval is indispensable in a compliance corpus: dense embeddings
compress meaning, and in doing so they blur exact tokens. The queries that
matter most here contain literal strings a compliance officer types verbatim -
"10,000", "25 percent", "Section 4.3", "SYN-AML-REG-001", "politically exposed
person". BM25 scores those exactly; a 384-dimension dense vector does not
distinguish 10,000 from 25,000 reliably. Dense retrieval covers paraphrase,
BM25 covers precision on literals. Neither alone is sufficient.

BM25 scoring formula (Robertson/Sparck Jones, as implemented by ``rank_bm25``):

    score(q, d) = sum over terms t in q of
                  IDF(t) * ( f(t,d) * (k1 + 1) )
                          / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    IDF(t) = ln( (N - n(t) + 0.5) / (n(t) + 0.5) + 1 )

where ``k1`` controls term-frequency saturation and ``b`` controls
length-normalisation strength.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ..logging_utils import get_logger
from ..schemas import Chunk

log = get_logger("retrieval.bm25")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*", re.IGNORECASE)

# Deliberately small stopword list. Standard lists strip "not", "no", "within",
# "before" and "after" - all of which carry obligation meaning in this domain.
_STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "be", "by", "with", "as", "at", "that", "this", "it", "its", "from",
}


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenisation that preserves numeric literals.

    ``"10,000"`` and ``"4.3.1"`` survive as single tokens, which is exactly the
    behaviour needed for threshold and clause-reference queries.
    """
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in _STOPWORDS]


class BM25Store:
    """Persisted BM25Okapi index aligned positionally with the vector store."""

    INDEX_FILE = "bm25.pkl"
    INFO_FILE = "bm25_info.json"

    def __init__(self, index_dir: str | Path, k1: float = 1.5, b: float = 0.75):
        self.index_dir = Path(index_dir)
        self.k1 = float(k1)
        self.b = float(b)
        self._bm25 = None
        self.chunk_ids: List[str] = []
        self.corpus_tokens: List[List[str]] = []

    def build(self, chunks: Sequence[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        # BM25 indexes ``embed_text`` (which carries the contextual header), so
        # heading terms such as "Reporting Timeline" are lexically matchable.
        self.corpus_tokens = [tokenize(c.embed_text or c.text) for c in chunks]
        self.chunk_ids = [c.chunk_id for c in chunks]
        self._bm25 = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)
        avgdl = (
            sum(len(t) for t in self.corpus_tokens) / len(self.corpus_tokens)
            if self.corpus_tokens else 0.0
        )
        log.info("BM25 index built: %d documents, k1=%.2f, b=%.2f, avgdl=%.1f",
                 len(self.chunk_ids), self.k1, self.b, avgdl)

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with (self.index_dir / self.INDEX_FILE).open("wb") as handle:
            pickle.dump(
                {
                    "chunk_ids": self.chunk_ids,
                    "corpus_tokens": self.corpus_tokens,
                    "k1": self.k1,
                    "b": self.b,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        (self.index_dir / self.INFO_FILE).write_text(
            json.dumps({"n_documents": len(self.chunk_ids), "k1": self.k1, "b": self.b},
                       indent=2),
            encoding="utf-8",
        )
        log.info("BM25 index persisted to %s", self.index_dir)

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25Store":
        from rank_bm25 import BM25Okapi

        directory = Path(index_dir)
        path = directory / cls.INDEX_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"No BM25 index at {directory}. Run `python run.py ingest` first."
            )
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        store = cls(directory, k1=payload.get("k1", 1.5), b=payload.get("b", 0.75))
        store.chunk_ids = payload["chunk_ids"]
        store.corpus_tokens = payload["corpus_tokens"]
        store._bm25 = BM25Okapi(store.corpus_tokens, k1=store.k1, b=store.b)
        log.info("BM25 index loaded: %d documents", len(store.chunk_ids))
        return store

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float, int]]:
        """Return ``(chunk_id, bm25_score, rank)`` triples, rank starting at 1."""
        if self._bm25 is None or not self.chunk_ids:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        # Stable ordering: score desc, then chunk_id asc -> deterministic ties.
        order = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.chunk_ids[i]),
        )[: int(top_k)]
        return [
            (self.chunk_ids[i], float(scores[i]), rank)
            for rank, i in enumerate(order, start=1)
            if scores[i] > 0.0
        ]

    def __len__(self) -> int:
        return len(self.chunk_ids)
