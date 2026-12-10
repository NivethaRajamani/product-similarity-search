"""Common interface for every representation method."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from scipy import sparse

Matrix = "np.ndarray | sparse.csr_matrix"


def l2_normalise(x):
    """Row-wise L2 normalisation for dense or sparse input. Zero rows stay zero."""
    if sparse.issparse(x):
        norms = np.sqrt(x.multiply(x).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        return sparse.diags(1.0 / norms) @ x
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class BaseEmbedder(ABC):
    """fit() learns from cleaned catalogue text; transform() maps any text to unit vectors.

    Input is always a list of *cleaned* strings (tokens separated by spaces). Output rows are
    L2-normalised, so cosine similarity is just a dot product.
    """
    name = "base"

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> "BaseEmbedder": ...

    @abstractmethod
    def transform(self, texts: Sequence[str]): ...

    def explain(self, text: str) -> list[dict]:
        """Per-token diagnostics for the dry run (known / OOV, weight)."""
        return [{"token": t} for t in text.split()]
