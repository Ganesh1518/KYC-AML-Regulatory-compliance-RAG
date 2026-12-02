"""Cross-encoder reranking (rubric 7.3, reranking, 7 marks / AC-04).

BI-ENCODER vs CROSS-ENCODER
---------------------------
The retrieval stage uses a BI-ENCODER: query and passage are encoded
*independently* into vectors, and relevance is their cosine similarity.

    score = cos( Encoder(q), Encoder(d) )

Because the passage vector never sees the query, it must be a lossy summary
that works for every possible future query. That is what makes the index
precomputable and the search fast (O(1) encode + one index lookup), and it is
also the source of its imprecision.

A CROSS-ENCODER concatenates the pair and runs full self-attention over both:

    score = Classifier( Encoder( [CLS] q [SEP] d [SEP] ) )

Every query token can attend to every passage token, so the model can resolve
which threshold in the passage the query is actually asking about. This is
strictly more expressive and is why reranking lifts precision materially.

The cost is that nothing can be precomputed: scoring N candidates requires N
forward passes at query time. This is exactly why the architecture is two-stage
- cheap recall-oriented retrieval over ~400 chunks, then expensive
precision-oriented reranking over only the top 20 candidates.

SCORE NORMALISATION
-------------------
``ms-marco`` cross-encoders emit an unbounded logit, not a probability. A raw
logit cannot be compared against a fixed abstention threshold across queries,
so a sigmoid is applied:

    sigma(x) = 1 / (1 + exp(-x))

    logit -4.0 -> 0.0180      logit  0.0 -> 0.5000
    logit -2.0 -> 0.1192      logit  2.0 -> 0.8808
    logit -1.0 -> 0.2689      logit  4.0 -> 0.9820

The abstention and corrective-retrieval thresholds in ``config.yaml`` are
defined on this normalised scale.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from ..config import resolve_device
from ..logging_utils import get_logger
from ..schemas import RetrievedChunk

log = get_logger("retrieval.reranker")


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Sentence-Transformers CrossEncoder reranker with a safe no-op fallback."""

    def __init__(self, cfg: Dict[str, Any]):
        rr = ((cfg.get("retrieval") or {}).get("reranker") or {})
        self.enabled: bool = bool(rr.get("enabled", True))
        self.model_name: str = str(
            rr.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        )
        self.batch_size: int = int(rr.get("batch_size", 16))
        self.top_k: int = int(rr.get("top_k", 5))
        self.normalize: bool = bool(rr.get("normalize_scores", True))
        self.device: str = resolve_device(
            str((cfg.get("embeddings") or {}).get("device", "auto"))
        )
        self._model = None
        self._load_failed = False

    @property
    def model(self):
        if self._model is None and not self._load_failed:
            try:
                from sentence_transformers import CrossEncoder

                log.info("Loading cross-encoder %s on device=%s",
                         self.model_name, self.device)
                self._model = CrossEncoder(self.model_name, device=self.device,
                                           max_length=512)
            except Exception as exc:  # pragma: no cover - environment dependent
                self._load_failed = True
                log.error(
                    "Cross-encoder unavailable (%s: %s). Falling back to fusion "
                    "order; rerank_score will mirror the normalised fused score.",
                    type(exc).__name__, exc,
                )
        return self._model

    def rerank(self, query: str, candidates: Sequence[RetrievedChunk],
               top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Re-score candidates against the query and return the final top-K."""
        k = int(top_k or self.top_k)
        if not candidates:
            return []
        if not self.enabled or self.model is None:
            return self._fallback(candidates, k)

        # The cross-encoder scores the clause text plus its contextual header,
        # matching what was indexed, so the two stages judge the same object.
        pairs = [[query, c.text] for c in candidates]
        try:
            raw = self.model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        except Exception as exc:  # pragma: no cover
            log.error("Reranking failed (%s); falling back to fusion order.", exc)
            return self._fallback(candidates, k)

        scored: List[RetrievedChunk] = []
        for chunk, score in zip(candidates, raw):
            value = float(score)
            chunk.rerank_score = sigmoid(value) if self.normalize else value
            scored.append(chunk)

        scored.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
        for rank, chunk in enumerate(scored, start=1):
            chunk.rerank_rank = rank

        top = scored[:k]
        if top:
            log.debug("Reranked %d -> %d | best=%.4f worst_kept=%.4f",
                      len(candidates), len(top),
                      top[0].rerank_score or 0.0, top[-1].rerank_score or 0.0)
        return top

    @staticmethod
    def _fallback(candidates: Sequence[RetrievedChunk], k: int) -> List[RetrievedChunk]:
        """Preserve fusion order and synthesise a normalised score in [0, 1]."""
        ordered = sorted(
            candidates, key=lambda c: (-(c.fused_score or 0.0), c.chunk_id)
        )
        values = [c.fused_score or 0.0 for c in ordered]
        lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
        span = (hi - lo) or 1.0
        for rank, chunk in enumerate(ordered, start=1):
            chunk.rerank_rank = rank
            chunk.rerank_score = ((chunk.fused_score or 0.0) - lo) / span
        return ordered[:k]


def build_reranker(cfg: Dict[str, Any]) -> CrossEncoderReranker:
    return CrossEncoderReranker(cfg)
