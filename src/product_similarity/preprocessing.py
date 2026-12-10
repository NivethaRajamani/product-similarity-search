"""Text cleaning and product-document construction.

Pipeline for one string:  unicode-normalise -> lowercase -> strip possessives ->
keep alphanumerics -> drop stop-words / retail noise / model codes -> cleaned text.
The cleaned text is a space-separated string, which every embedder accepts.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Mapping

import pandas as pd

from .config import DataConfig, PreprocessConfig

STOPWORDS = frozenset(
    """a an the and or of for with without in on at to from by as is are be this that it its
    into over under up out off per via your you our new""".split()
)
# Words common in marketplace titles that say nothing about *what* the product is.
RETAIL_NOISE = frozenset(
    "pack pcs pc piece pieces set combo pair free shipping original genuine latest".split()
)

_POSSESSIVE = re.compile(r"[’']s\b")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_HAS_DIGIT = re.compile(r"\d")
_HAS_ALPHA = re.compile(r"[a-z]")


class TextPreprocessor:
    def __init__(self, cfg: PreprocessConfig | None = None):
        self.cfg = cfg or PreprocessConfig()

    # ---- single string -------------------------------------------------
    def normalise(self, text: object) -> str:
        if text is None or (isinstance(text, float) and text != text):
            return ""
        text = unicodedata.normalize("NFKD", str(text))
        text = text.encode("ascii", "ignore").decode("ascii").lower()
        text = text.replace("&", " and ")
        text = _POSSESSIVE.sub("", text)            # men's -> men, women's -> women
        return _NON_ALNUM.sub(" ", text).strip()

    def _keep(self, tok: str) -> bool:
        c = self.cfg
        if len(tok) < c.min_token_len:
            return False
        if c.remove_stopwords and tok in STOPWORDS:
            return False
        if c.remove_retail_noise and tok in RETAIL_NOISE:
            return False
        if c.drop_model_codes:
            if tok.isdigit() and len(tok) > 5:                       # 8901234567
                return False
            if len(tok) >= 7 and _HAS_DIGIT.search(tok) and _HAS_ALPHA.search(tok):   # p188br1f
                return False
        return True

    def tokenize(self, text: object) -> list[str]:
        return [t for t in self.normalise(text).split() if self._keep(t)]

    def clean(self, text: object) -> str:
        return " ".join(self.tokenize(text))

    # ---- product documents ---------------------------------------------
    def build_document(self, fields: Mapping[str, object], data_cfg: DataConfig) -> str:
        """Join title, description, brand and category into one cleaned document.

        Field repetition (PreprocessConfig.field_weights) is a cheap way to weight a field.
        If everything cleans away, fall back to the normalised raw title so that the
        product is never silently un-searchable.
        """
        w = self.cfg.field_weights
        parts: list[str] = []
        groups = [("title", [data_cfg.title_col]),
                  ("description", [data_cfg.description_col] if data_cfg.description_col else []),
                  ("brand", [data_cfg.brand_col] if data_cfg.brand_col else []),
                  ("category", list(data_cfg.category_cols))]
        for group, cols in groups:
            for col in cols:
                text = self.clean(fields.get(col, ""))
                if text:
                    parts.extend([text] * max(0, int(w.get(group, 1))))
        doc = " ".join(parts)
        return doc or self.normalise(fields.get(data_cfg.title_col, ""))

    def build_documents(self, df: pd.DataFrame, data_cfg: DataConfig) -> list[str]:
        cols = [c for c in data_cfg.text_cols if c in df.columns]
        records = df[cols].to_dict("records")
        return [self.build_document(r, data_cfg) for r in records]

    def title_key(self, title: object) -> str:
        """Order-insensitive key used to detect duplicate listings of the same title."""
        return " ".join(sorted(set(self.normalise(title).split())))
