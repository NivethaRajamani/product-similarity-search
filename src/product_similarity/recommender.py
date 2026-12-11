"""End-to-end recommender: catalogue in, ranked similar products out."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .data_loader import load_catalogue
from .embeddings import build_embedder
from .preprocessing import TextPreprocessor
from .similarity import cosine_scores, top_n
from .utils import get_logger, timer

log = get_logger()
_ARTIFACT = "recommender.joblib"


class ProductRecommender:
    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()
        self.pre = TextPreprocessor(self.cfg.preprocess)
        self.embedder = None
        self.catalogue: Optional[pd.DataFrame] = None
        self.documents: list[str] = []
        self.matrix = None
        self._id_to_row: dict[str, int] = {}
        self._title_keys: np.ndarray | None = None

    # ------------------------------------------------------------------ build
    def fit(self, catalogue: pd.DataFrame | None = None, index: pd.DataFrame | None = None) -> "ProductRecommender":
        """Learn the representation from `catalogue` and index `index` (default: the same rows).

        Passing a different `index` lets the evaluation fit on a training split while
        searching a larger catalogue; normally just call fit(df).
        """
        d = self.cfg.data
        df = catalogue if catalogue is not None else load_catalogue(d)
        with timer("Pre-processing"):
            train_docs = self.pre.build_documents(df, d)
        self.embedder = build_embedder(self.cfg.model)
        with timer(f"Training {self.embedder.name} representation"):
            self.embedder.fit(train_docs)
        self.index_catalogue(index if index is not None else df,
                             docs=train_docs if index is None else None)
        return self

    def index_catalogue(self, df: pd.DataFrame, docs: list[str] | None = None) -> None:
        """(Re)embed a catalogue with the already-trained embedder. Also how new products are added in bulk."""
        d = self.cfg.data
        self.catalogue = df.reset_index(drop=True)
        self.documents = docs if docs is not None else self.pre.build_documents(self.catalogue, d)
        with timer("Embedding catalogue"):
            self.matrix = self.embedder.transform(self.documents)
        self._id_to_row = {pid: i for i, pid in enumerate(self.catalogue[d.id_col])}
        self._title_keys = np.array([self.pre.title_key(t) for t in self.catalogue[d.title_col]], dtype=object)
        log.info("Indexed %d products | matrix %s", len(self.catalogue), self.matrix.shape)

    # ----------------------------------------------------------------- search
    def recommend(self, query: str, top_n_results: int | None = None, **kw) -> pd.DataFrame:
        """Auto-detect: a known catalogue id -> by id, anything else -> treated as product text."""
        if str(query).strip() in self._id_to_row:
            return self.recommend_by_id(str(query).strip(), top_n_results, **kw)
        return self.recommend_by_text(str(query), top_n_results, **kw)

    def recommend_by_id(self, product_id: str, top_n_results: int | None = None, **kw) -> pd.DataFrame:
        if product_id not in self._id_to_row:
            raise KeyError(f"Unknown product id '{product_id}'.")
        row = self._id_to_row[product_id]
        d = self.cfg.data
        return self._search(self.matrix[row], top_n_results, self_row=row,
                            query_title=self.catalogue.at[row, d.title_col], **kw)

    def recommend_by_text(self, text: str, top_n_results: int | None = None, **kw) -> pd.DataFrame:
        """Recommend for plain product text (also the path for products not in the catalogue)."""
        doc = self.pre.build_document({self.cfg.data.title_col: text}, self.cfg.data)
        if not doc.strip():
            raise ValueError("Query text is empty after cleaning; please give a product title or description.")
        vec = self.embedder.transform([doc])
        if _is_zero(vec):
            log.warning("No known words in query; results will be unreliable (all similarities 0).")
        return self._search(vec[0] if not hasattr(vec, "tocsr") else vec, top_n_results,
                            query_title=text, **kw)

    def _search(self, qvec, n: int | None, self_row: int | None = None,
                query_title: str = "", category: str | None = None) -> pd.DataFrame:
        s, d = self.cfg.search, self.cfg.data
        n = n or s.top_n
        scores = cosine_scores(self.matrix, qvec)

        exclude = np.zeros(len(scores), dtype=bool)
        if self_row is not None:
            exclude[self_row] = True
        qkey = self.pre.title_key(query_title)
        if s.exclude_duplicate_titles and qkey:
            exclude |= self._title_keys == qkey                     # twins of the query
        if category:
            main = d.category_cols[-1]
            exclude |= (self.catalogue[main].str.lower() != category.lower()).to_numpy()

        pool = top_n(scores, n * s.candidate_pool_factor if s.exclude_duplicate_titles else n, exclude)
        picked, seen = [], set()
        for idx in pool:
            key = self._title_keys[idx]
            if s.exclude_duplicate_titles and key in seen:
                continue
            seen.add(key)
            picked.append(idx)
            if len(picked) == n:
                break

        out = self.catalogue.iloc[picked].copy()
        out.insert(0, "similarity", np.round(scores[picked], 4))
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        keep = ["rank", d.id_col, d.title_col, *d.category_cols, "similarity",
                *[c for c in d.display_cols if c in out.columns]]
        return out[[c for c in keep if c in out.columns]].reset_index(drop=True)

    # ------------------------------------------------------------ persistence
    def save(self, directory: str | Path | None = None) -> Path:
        directory = Path(directory or self.cfg.model_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / _ARTIFACT
        joblib.dump({"config": self.cfg, "embedder": self.embedder, "catalogue": self.catalogue,
                     "documents": self.documents, "matrix": self.matrix}, path, compress=3)
        log.info("Saved model -> %s", path)
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "ProductRecommender":
        path = Path(directory)
        path = path if path.suffix == ".joblib" else path / _ARTIFACT
        if not path.exists():
            raise FileNotFoundError(f"No saved model at {path}. Run `python main.py build` first.")
        blob = joblib.load(path)
        rec = cls(blob["config"])
        rec.embedder, rec.catalogue = blob["embedder"], blob["catalogue"]
        rec.documents, rec.matrix = blob["documents"], blob["matrix"]
        d = rec.cfg.data
        rec._id_to_row = {pid: i for i, pid in enumerate(rec.catalogue[d.id_col])}
        rec._title_keys = np.array([rec.pre.title_key(t) for t in rec.catalogue[d.title_col]], dtype=object)
        return rec


def _is_zero(vec) -> bool:
    return (vec.nnz == 0) if hasattr(vec, "nnz") else not np.any(vec)
