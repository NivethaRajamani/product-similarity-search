"""Step-by-step walkthrough of one query: the 'dry run' required for the explanation video."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .recommender import ProductRecommender
from .similarity import cosine_scores


def _hr(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def dry_run(rec: ProductRecommender, query: str, top_n: int = 5) -> None:
    d = rec.cfg.data
    pd.set_option("display.width", 220, "display.max_colwidth", 70)

    _hr("STAGE 0 - INPUT")
    if query in rec._id_to_row:
        row = rec._id_to_row[query]
        rec_row = rec.catalogue.iloc[row]
        print(f"Query is a catalogue id: {query}")
        print(rec_row[[d.id_col, d.title_col, *d.category_cols]].to_string())
        fields = {c: rec_row[c] for c in d.text_cols if c in rec_row}
        title = rec_row[d.title_col]
    else:
        print(f"Query is plain text: {query!r}")
        fields, title = {d.title_col: query}, query

    _hr("STAGE 1 - TEXT PRE-PROCESSING")
    for col, val in fields.items():
        print(f"{col:>14}: {val!r}\n{'':>14}  -> {rec.pre.tokenize(val)}")
    doc = rec.pre.build_document(fields, d)
    print(f"\nFinal product document:\n  {doc!r}")

    _hr(f"STAGE 2 - REPRESENTATION ({rec.embedder.name})")
    for r in rec.embedder.explain(doc):
        print("  ", r)
    vec = rec.embedder.transform([doc])
    if hasattr(vec, "toarray"):
        dense = vec.toarray()[0]
        print(f"\nSparse TF-IDF vector: {int((dense != 0).sum())} non-zero of {dense.size} dims, L2 norm = {np.linalg.norm(dense):.3f}")
    else:
        print(f"\nDocument vector (first 8 of {vec.shape[1]} dims): {np.round(vec[0][:8], 3)}")
        print(f"L2 norm = {np.linalg.norm(vec[0]):.3f}  (unit length, so cosine = dot product)")

    _hr("STAGE 3 - SIMILARITY AGAINST THE WHOLE CATALOGUE")
    q = vec[0] if not hasattr(vec, "toarray") else vec
    scores = cosine_scores(rec.matrix, q)
    print(f"Scored {len(scores):,} products | min {scores.min():.3f} | mean {scores.mean():.3f} | max {scores.max():.3f}")

    _hr(f"STAGE 4 - TOP-{top_n} RANKED RECOMMENDATIONS")
    result = rec.recommend(query, top_n)
    print(result.drop(columns=[c for c in ("image", "link") if c in result.columns]).to_string(index=False))

    best = result.iloc[0]
    best_row = rec._id_to_row[best[d.id_col]]
    _hr("STAGE 5 - WHY #1 WON (worked cosine example)")
    print(f"Candidate document: {rec.documents[best_row]!r}")
    cand = rec.matrix[best_row]
    cand = cand.toarray()[0] if hasattr(cand, "toarray") else cand
    qd = vec.toarray()[0] if hasattr(vec, "toarray") else vec[0]
    print(f"dot(query, candidate) = {float(np.dot(qd, cand)):.4f}   (reported similarity {best['similarity']})")
