"""Shared low-level retrieval primitives used by both query pipelines and the evaluator."""

from __future__ import annotations

import numpy as np

# Reciprocal rank fusion constant (see iterations.md for tuning history)
RRF_K = 60


def cosine_top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return the top-k (index, score) pairs by cosine similarity.

    Assumes query_vec and each row of matrix are already L2-normalised,
    so the dot product equals the cosine similarity.
    """
    scores = matrix @ query_vec
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_indices]


def rrf_merge(
    dense_ranked: list[int],
    sparse_ranked: list[int],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Merge two ranked lists with Reciprocal Rank Fusion.

    Each list contributes 1/(k + rank + 1) to the fused score, so items
    ranked highly in both lists float to the top regardless of raw score scale.
    """
    scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_ranked):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sparse_ranked):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
