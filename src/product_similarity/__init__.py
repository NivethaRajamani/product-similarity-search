"""Product Recommendation Similarity System (semantic product-to-product search)."""
from .config import Config, DataConfig, PreprocessConfig, ModelConfig, SearchConfig
from .recommender import ProductRecommender

__all__ = [
    "Config", "DataConfig", "PreprocessConfig", "ModelConfig", "SearchConfig",
    "ProductRecommender",
]
__version__ = "1.0.0"
