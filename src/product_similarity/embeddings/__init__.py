from .base import BaseEmbedder, l2_normalise
from .sbert import SBertEmbedder
from .tfidf import TfidfEmbedder
from .word_vectors import FastTextEmbedder, Word2VecEmbedder

REGISTRY = {
    "tfidf": TfidfEmbedder,
    "word2vec": Word2VecEmbedder,
    "fasttext": FastTextEmbedder,
    "sbert": SBertEmbedder,
}


def build_embedder(model_cfg) -> BaseEmbedder:
    """Create an embedder from a ModelConfig (or any object with the same attributes)."""
    name = model_cfg.embedder.lower()
    if name not in REGISTRY:
        raise ValueError(f"Unknown embedder '{name}'. Choose from {sorted(REGISTRY)}.")
    return REGISTRY[name](**vars(model_cfg))
