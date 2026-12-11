"""Word2Vec and FastText embedders with IDF-weighted averaging (+ SIF common-component removal).

Sentence vector = sum_i idf(w_i) * unit(v(w_i)) / sum_i idf(w_i), then remove the first
principal component, then L2-normalise.

 * IDF weights make rare, discriminative words ("sunglasses") count more than generic ones ("men").
 * FastText builds vectors from character n-grams, so words never seen in training
   (typos, new brands, "sunglases") still get a meaningful vector. Word2Vec cannot: its
   out-of-vocabulary words are skipped.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Optional, Sequence

import numpy as np
from gensim.models import FastText, Word2Vec

from .base import BaseEmbedder, l2_normalise


class _WordVectorEmbedder(BaseEmbedder):
    model_cls = None
    handles_oov = False

    def __init__(self, vector_size=100, window=5, min_count=2, epochs=15, sg=1, negative=10,
                 workers=4, seed=42, remove_principal_component=True, **_):
        self.params = dict(vector_size=vector_size, window=window, min_count=min_count,
                           epochs=epochs, sg=sg, negative=negative, workers=workers, seed=seed)
        self.remove_pc = remove_principal_component
        self.model = None
        self.idf: dict[str, float] = {}
        self.default_idf = 1.0
        self.pc: Optional[np.ndarray] = None

    # ---- training ------------------------------------------------------
    def fit(self, texts: Sequence[str]):
        sentences = [t.split() for t in texts]
        p = self.params
        self.model = self.model_cls(
            sentences=sentences, vector_size=p["vector_size"], window=p["window"],
            min_count=p["min_count"], sg=p["sg"], negative=p["negative"], epochs=p["epochs"],
            workers=p["workers"], seed=p["seed"],
        )
        n = len(sentences)
        df = Counter(w for s in sentences for w in set(s))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}
        self.default_idf = math.log(1 + n) + 1.0         # unseen word = as rare as it gets
        raw = self._pool(sentences)
        if self.remove_pc:
            sample = raw[np.random.RandomState(p["seed"]).permutation(len(raw))[:20000]]
            self.pc = np.linalg.svd(sample, full_matrices=False)[2][0].astype("float32")
        return self

    # ---- encoding ------------------------------------------------------
    def _word_vec(self, word: str) -> Optional[np.ndarray]:
        raise NotImplementedError

    def _pool(self, sentences: list[list[str]]) -> np.ndarray:
        dim = self.params["vector_size"]
        out = np.zeros((len(sentences), dim), dtype="float32")
        cache: dict[str, Optional[np.ndarray]] = {}
        for i, sent in enumerate(sentences):
            acc, wsum = np.zeros(dim, dtype="float32"), 0.0
            for w in sent:
                if w not in cache:
                    v = self._word_vec(w)
                    if v is not None:
                        norm = np.linalg.norm(v)
                        v = v / norm if norm > 0 else None
                    cache[w] = v
                v = cache[w]
                if v is None:
                    continue
                weight = self.idf.get(w, self.default_idf)
                acc += weight * v
                wsum += weight
            if wsum > 0:
                out[i] = acc / wsum
        return out

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        raw = self._pool([t.split() for t in texts])
        if self.remove_pc and self.pc is not None:
            nonzero = np.linalg.norm(raw, axis=1) > 0
            raw[nonzero] -= np.outer(raw[nonzero] @ self.pc, self.pc)
        return l2_normalise(raw)

    def explain(self, text: str) -> list[dict]:
        rows = []
        for t in text.split():
            v = self._word_vec(t)
            in_vocab = t in self.model.wv.key_to_index
            rows.append({"token": t, "in_vocab": in_vocab,
                         "used": v is not None,
                         "idf": round(self.idf.get(t, self.default_idf), 3),
                         "vec_head": [round(float(x), 3) for x in (v[:4] if v is not None else [])]})
        return rows


class Word2VecEmbedder(_WordVectorEmbedder):
    name = "word2vec"
    model_cls = Word2Vec
    handles_oov = False

    def _word_vec(self, word):
        wv = self.model.wv
        return wv[word] if word in wv.key_to_index else None     # OOV words are skipped


class FastTextEmbedder(_WordVectorEmbedder):
    name = "fasttext"
    model_cls = FastText
    handles_oov = True

    def _word_vec(self, word):
        try:
            return self.model.wv[word]               # synthesised from character n-grams if OOV
        except KeyError:                             # no n-gram overlap at all
            return None
