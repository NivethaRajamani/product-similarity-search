"""Load and sanity-clean a product catalogue (CSV or JSON)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig
from .utils import get_logger

log = get_logger()


def _to_number(series: pd.Series) -> pd.Series:
    """'₹1,249' -> 1249.0, '1,234' -> 1234.0, junk such as 'Get'/'FREE' -> NaN."""
    cleaned = (
        series.astype("string")
        .str.replace(r"[₹$€£,\s]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_catalogue(cfg: DataConfig, path: str | Path | None = None) -> pd.DataFrame:
    """Read the catalogue and return a clean DataFrame indexed 0..n-1.

    Cleaning rules (kept deliberately small and explicit):
      * rows without an id or without a title are dropped (nothing to embed),
      * duplicate ids keep the first occurrence,
      * text columns are stripped; missing optional text becomes "",
      * numeric display columns are coerced; invalid values become NaN.
    """
    path = Path(path or cfg.csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Catalogue not found: {path}")

    if path.suffix.lower() == ".json":
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path, dtype="string", keep_default_na=True)

    missing = [c for c in (cfg.id_col, cfg.title_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Catalogue is missing required column(s) {missing}. Found columns: {list(df.columns)}. "
            "Use --id-col / --title-col to map your schema."
        )

    n_raw = len(df)
    text_cols = [c for c in cfg.text_cols if c in df.columns]
    for col in text_cols + [cfg.id_col]:
        df[col] = df[col].astype("string").str.strip()

    df = df.dropna(subset=[cfg.id_col, cfg.title_col])
    df = df[(df[cfg.id_col] != "") & (df[cfg.title_col] != "")]
    df = df.drop_duplicates(subset=cfg.id_col, keep="first")

    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)
    df[cfg.id_col] = df[cfg.id_col].astype(str)

    for col in ("discount_price", "actual_price", "ratings", "no_of_ratings"):
        if col in df.columns:
            df[col] = _to_number(df[col])

    df = df.reset_index(drop=True)
    log.info("Loaded %d products (%d dropped as unusable) from %s", len(df), n_raw - len(df), path.name)
    return df
