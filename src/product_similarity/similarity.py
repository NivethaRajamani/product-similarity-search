"""Cosine similarity and top-N ranking."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def cosine_scores(matrix, query) -> np.ndarray:
    """Cosine similarity of one query vector against every row.

    Rows and query are already L2-normalised, so cosine == dot product.
    Works for dense (fastText/word2vec/sbert) and sparse (TF-IDF) matrices.
    """
    if sparse.issparse(matrix):
        q = query if sparse.issparse(query) else sparse.csr_matrix(np.atleast_2d(query))
        return np.asarray((matrix @ q.T).todense()).ravel()
    q = query.toarray().ravel() if sparse.issparse(query) else np.asarray(query).ravel()
    return matrix @ q


def top_n(scores: np.ndarray, n: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Indices of the n highest scores, best first. `exclude` is a boolean mask of rows to skip."""
    scores = scores.astype("float64", copy=True)
    if exclude is not None:
        scores[exclude] = -np.inf
    n = min(n, int(np.isfinite(scores).sum()))
    if n <= 0:
        return np.array([], dtype=int)
    part = np.argpartition(-scores, n - 1)[:n]          # O(N), no full sort
    return part[np.argsort(-scores[part], kind="stable")]
