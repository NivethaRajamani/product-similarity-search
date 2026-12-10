"""Central configuration. Every tunable lives here so no module hard-codes a value."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    """Describes the catalogue schema, so the system is not tied to one dataset."""
    csv_path: Path = PROJECT_ROOT / "data" / "Amazon-Products-50k.csv"
    id_col: str = "catalogue_id"
    title_col: str = "name"
    description_col: Optional[str] = None          # this dataset has none; used if present
    category_cols: Tuple[str, ...] = ("sub_category", "main_category")
    brand_col: Optional[str] = None
    # Columns only shown in the output (never embedded).
    display_cols: Tuple[str, ...] = ("discount_price", "actual_price", "ratings", "link", "image")

    @property
    def text_cols(self) -> Tuple[str, ...]:
        """All columns that are turned into the product 'document', in order."""
        cols = [self.title_col]
        if self.description_col:
            cols.append(self.description_col)
        if self.brand_col:
            cols.append(self.brand_col)
        cols.extend(self.category_cols)
        return tuple(cols)


@dataclass
class PreprocessConfig:
    remove_stopwords: bool = True
    remove_retail_noise: bool = True      # "pack", "pcs", "combo of" ... carry little meaning
    drop_model_codes: bool = True         # e.g. "p188br1f", 6+ digit numbers
    min_token_len: int = 2
    # How many times each field is repeated in the document (acts as a field weight).
    field_weights: dict = field(default_factory=lambda: {"title": 1, "description": 1, "brand": 1, "category": 1})


@dataclass
class ModelConfig:
    embedder: str = "fasttext"            # tfidf | word2vec | fasttext | sbert
    vector_size: int = 100
    window: int = 5
    min_count: int = 2
    epochs: int = 15
    sg: int = 1                           # 1 = skip-gram (better for short texts / rare words)
    negative: int = 10
    workers: int = 4
    seed: int = 42
    remove_principal_component: bool = True   # SIF-style common component removal
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class SearchConfig:
    top_n: int = 10
    exclude_duplicate_titles: bool = True  # do not return the same title twice / the query's twin
    candidate_pool_factor: int = 10        # fetch top_n * factor, then de-duplicate


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    model_dir: Path = PROJECT_ROOT / "models"
    output_dir: Path = PROJECT_ROOT / "outputs"
