"""Quantitative checks.

The catalogue has no ground-truth "similar product" pairs, so we use the product category as a
proxy label: a recommendation is "relevant" if it shares the query's sub_category (strict) or
main_category (loose).  Caveats, stated honestly:
  * labels are noisy (e.g. a watch strap filed under "Strollers & Prams"),
  * when the category text is part of the embedded document, category precision is partly built in.
    The `title-only` setting removes that circularity and is the number to trust.
Held-out protocol: the embedder is trained on 80 % of the catalogue; queries come from the other 20 %
(products and words never seen in training) and are searched against the training index.
"""
from __future__ import annotations

import copy
import random
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .recommender import ProductRecommender
from .utils import get_logger

log = get_logger()


def split_catalogue(df: pd.DataFrame, cfg: Config, test_size=0.2, seed=42):
    rng = np.random.RandomState(seed)
    mask = rng.rand(len(df)) < test_size
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def add_typos(text: str, rate: float, rng: random.Random) -> str:
    """Corrupt a fraction of longer words (swap/drop a character) to mimic misspellings."""
    out = []
    for w in text.split():
        if len(w) > 4 and rng.random() < rate:
            i = rng.randrange(1, len(w) - 2)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:] if rng.random() < 0.5 else w[:i] + w[i + 1:]
        out.append(w)
    return " ".join(out)


def precision_at_k(rec: ProductRecommender, queries: pd.DataFrame, k: int = 10,
                   typo_rate: float = 0.0, seed: int = 0) -> dict:
    d = rec.cfg.data
    sub_col, main_col = d.category_cols[0], d.category_cols[-1]
    cat = rec.catalogue.set_index(d.id_col)
    rng = random.Random(seed)
    p_sub, p_main, empty = [], [], 0
    for _, q in queries.iterrows():
        text = q[d.title_col]
        if typo_rate:
            text = add_typos(text, typo_rate, rng)
        try:
            res = rec.recommend_by_text(text, k)
        except ValueError:
            empty += 1
            continue
        if res.empty:
            continue
        got = cat.loc[res[d.id_col]]
        p_sub.append((got[sub_col].to_numpy() == q[sub_col]).mean())
        p_main.append((got[main_col].to_numpy() == q[main_col]).mean())
    return {f"P@{k} sub_category": round(float(np.mean(p_sub)), 4),
            f"P@{k} main_category": round(float(np.mean(p_main)), 4),
            "queries": len(p_sub), "skipped": empty}


def compare_embedders(df: pd.DataFrame, base_cfg: Config, embedders=("tfidf", "word2vec", "fasttext"),
                      n_queries: int = 1500, k: int = 10, typo_rate: float = 0.3,
                      category_settings=(True, False)) -> pd.DataFrame:
    """Fit each embedder on the train split and score held-out queries (clean and typo-corrupted)."""
    train, test = split_catalogue(df, base_cfg)
    queries = test.sample(min(n_queries, len(test)), random_state=1)
    rows = []
    for use_cat in category_settings:
        for name in embedders:
            cfg = copy.deepcopy(base_cfg)
            cfg.model.embedder = name
            if not use_cat:
                cfg.data = replace(cfg.data, category_cols=(cfg.data.category_cols[0], cfg.data.category_cols[-1]))
                cfg.preprocess.field_weights = {**cfg.preprocess.field_weights, "category": 0}
            rec = ProductRecommender(cfg).fit(train)
            clean = precision_at_k(rec, queries, k)
            noisy = precision_at_k(rec, queries, k, typo_rate=typo_rate)
            rows.append({
                "embedder": name,
                "text used": "title + category" if use_cat else "title only",
                f"P@{k} sub (clean)": clean[f"P@{k} sub_category"],
                f"P@{k} main (clean)": clean[f"P@{k} main_category"],
                f"P@{k} sub (typos)": noisy[f"P@{k} sub_category"],
                f"P@{k} main (typos)": noisy[f"P@{k} main_category"],
            })
            log.info("evaluated %s / %s", name, rows[-1]["text used"])
    return pd.DataFrame(rows)
