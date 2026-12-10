"""TF-IDF baseline (keyword matching). Kept for comparison, not as the main model."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import BaseEmbedder


class TfidfEmbedder(BaseEmbedder):
    name = "tfidf"

    def __init__(self, ngram_range=(1, 2), min_df: int = 2, **_):
        self.vectorizer = TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, ngram_range=ngram_range,
            min_df=min_df, sublinear_tf=True, dtype=np.float64,
        )

    def fit(self, texts: Sequence[str]):
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts: Sequence[str]):
        return self.vectorizer.transform(texts)      # already L2-normalised, sparse

    def explain(self, text: str) -> list[dict]:
        vocab = self.vectorizer.vocabulary_
        idf = dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_))
        return [{"token": t, "known": t in vocab, "idf": round(float(idf.get(t, 0.0)), 3)}
                for t in text.split()]
