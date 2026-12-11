"""Optional transformer sentence embeddings (pre-trained, no training on the catalogue).

Needs `pip install sentence-transformers` and internet once to download the model.
Disclose it in your write-up if you use it: the assessment requires naming pre-trained models.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import BaseEmbedder, l2_normalise


class SBertEmbedder(BaseEmbedder):
    name = "sbert"

    def __init__(self, sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2", **_):
        self.model_name = sbert_model
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("Install sentence-transformers to use the 'sbert' embedder.") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: Sequence[str]):
        self._load()
        return self                                   # nothing to learn

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        emb = self._load().encode(list(texts), batch_size=128, show_progress_bar=False)
        return l2_normalise(np.asarray(emb, dtype="float32"))

    def __getstate__(self):                           # do not pickle the heavy model
        state = self.__dict__.copy()
        state["_model"] = None
        return state
