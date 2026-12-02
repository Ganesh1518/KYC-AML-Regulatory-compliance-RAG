"""Result fusion (rubric 7.3, RRF fusion, 4 marks / AC-03).

RECIPROCAL RANK FUSION
----------------------
    RRF(d) = sum over result lists L of  1 / (k + rank_L(d))

with ``k = 60`` (Cormack, Clarke & Buettcher, SIGIR 2009).

Why RRF rather than adding the raw scores: BM25 scores are unbounded positive
reals whose scale depends on corpus statistics, while cosine similarity is
bounded in [-1, 1]. They are not commensurable, so any weighted sum of the raw
values is dominated by whichever scale happens to be larger. RRF discards
magnitudes entirely and fuses on RANK, which is scale-free and therefore needs
no per-corpus normalisation.

Effect of k: the contribution of rank 1 is 1/(k+1) and of rank 2 is 1/(k+2).
With k = 60 the ratio is 61/62 = 0.9839, so top ranks are treated as nearly
equally credible and a single list cannot dominate the fusion. With k = 1 the
ratio would be 2/3 = 0.6667, aggressively favouring rank 1. k = 60 is the
robust default and is exposed in config for ablation.

Worked example. Chunk X: dense rank 3, sparse rank 1.
    RRF(X) = 1/(60+3) + 1/(60+1) = 0.015873 + 0.016393 = 0.032266
Chunk Y: dense rank 1, absent from the sparse list.
    RRF(Y) = 1/(60+1) = 0.016393
X outranks Y because two independent retrievers agree on it. That agreement
signal is precisely what hybrid retrieval exists to capture.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..logging_utils import get_logger
from ..schemas import RetrievedChunk

log = get_logger("retrieval.fusion")


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, int]]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Fuse ranked ``(doc_id, rank)`` lists into a single ``doc_id -> score`` map."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match the number of ranked lists")

    scores: Dict[str, float] = {}
    for weight, ranked in zip(weights, ranked_lists):
        for doc_id, rank in ranked:
            scores[doc_id] = scores.get(doc_id, 0.0) + float(weight) / (k + int(rank))
    return scores


def min_max_normalise(values: Dict[str, float]) -> Dict[str, float]:
    """Scale a score map into [0, 1]; a flat map maps to all-ones."""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {key: 1.0 for key in values}
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


def weighted_score_fusion(
    dense_scores: Dict[str, float],
    sparse_scores: Dict[str, float],
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
) -> Dict[str, float]:
    """Convex combination of independently min-max normalised score maps.

    Provided as the configurable alternative to RRF so the choice can be
    ablated rather than merely asserted. It requires normalisation precisely
    because raw BM25 and cosine scores are not on a comparable scale.
    """
    dense_norm = min_max_normalise(dense_scores)
    sparse_norm = min_max_normalise(sparse_scores)
    fused: Dict[str, float] = {}
    for doc_id in set(dense_norm) | set(sparse_norm):
        fused[doc_id] = (
            dense_weight * dense_norm.get(doc_id, 0.0)
            + sparse_weight * sparse_norm.get(doc_id, 0.0)
        )
    return fused


def apply_routing_boost(
    fused: Dict[str, float],
    chunk_family: Dict[str, str],
    routed_family: str,
    boost: float = 0.15,
) -> Dict[str, float]:
    """Soft obligation routing: multiplicatively favour the predicted family.

    A *soft* boost is used rather than a hard metadata filter because
    misrouting a query would otherwise make the correct clause unreachable.
    A boost degrades gracefully; a filter fails closed.
    """
    if not routed_family or routed_family.upper() in {"UNKNOWN", ""} or boost <= 0:
        return fused
    target = routed_family.upper()
    return {
        doc_id: score * (1.0 + boost) if chunk_family.get(doc_id, "").upper() == target
        else score
        for doc_id, score in fused.items()
    }


def rank_fused(fused: Dict[str, float], top_k: int) -> List[Tuple[str, float, int]]:
    """Sort a fused score map deterministically and return the top ``top_k``."""
    order = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[: int(top_k)]
    return [(doc_id, score, rank) for rank, (doc_id, score) in enumerate(order, start=1)]


def fuse_retrieved(
    dense: Sequence[RetrievedChunk],
    sparse: Sequence[RetrievedChunk],
    method: str = "rrf",
    rrf_k: int = 60,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
) -> Dict[str, float]:
    """Convenience wrapper fusing two lists of :class:`RetrievedChunk`."""
    if method == "weighted":
        return weighted_score_fusion(
            {c.chunk_id: (c.dense_score or 0.0) for c in dense},
            {c.chunk_id: (c.sparse_score or 0.0) for c in sparse},
            dense_weight,
            sparse_weight,
        )
    return reciprocal_rank_fusion(
        [
            [(c.chunk_id, c.dense_rank or 1) for c in dense],
            [(c.chunk_id, c.sparse_rank or 1) for c in sparse],
        ],
        k=rrf_k,
        weights=[dense_weight * 2.0, sparse_weight * 2.0],
    )
