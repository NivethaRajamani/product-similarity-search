"""Command-line entry point.

  python main.py build                                   # train on the catalogue and save the model
  python main.py recommend --query P00005 --top-n 10      # by catalogue id
  python main.py recommend --query "wireless bluetooth earphones with mic" --format json
  python main.py evaluate                                 # compare TF-IDF / Word2Vec / FastText
  python main.py dry-run --query P00005                   # staged walkthrough for the video
  python main.py serve                                    # FastAPI + web UI at http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from product_similarity import Config, ProductRecommender  # noqa: E402
from product_similarity.data_loader import load_catalogue  # noqa: E402
from product_similarity.dry_run import dry_run  # noqa: E402
from product_similarity.evaluation import compare_embedders  # noqa: E402


def make_config(a: argparse.Namespace) -> Config:
    cfg = Config()
    if getattr(a, "data", None):
        cfg.data.csv_path = Path(a.data)
    if getattr(a, "id_col", None):
        cfg.data.id_col = a.id_col
    if getattr(a, "title_col", None):
        cfg.data.title_col = a.title_col
    if getattr(a, "description_col", None):
        cfg.data.description_col = a.description_col
    if getattr(a, "category_cols", None):
        cfg.data.category_cols = tuple(a.category_cols)
    if getattr(a, "model", None):
        cfg.model.embedder = a.model
    if getattr(a, "model_dir", None):
        cfg.model_dir = Path(a.model_dir)
    return cfg


def emit(df: pd.DataFrame, fmt: str, out: str | None) -> None:
    show = df.drop(columns=[c for c in ("image", "link") if c in df.columns]) if fmt == "table" else df
    if fmt == "json":
        text = df.to_json(orient="records", indent=2, force_ascii=False)
    elif fmt == "csv":
        text = df.to_csv(index=False)
    else:
        pd.set_option("display.width", 220, "display.max_colwidth", 70)
        text = show.to_string(index=False)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
        print(f"Wrote {out}")
    else:
        print(text)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Product recommendation similarity system")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", help="catalogue CSV/JSON path")
        sp.add_argument("--id-col"), sp.add_argument("--title-col"), sp.add_argument("--description-col")
        sp.add_argument("--category-cols", nargs="*")
        sp.add_argument("--model", choices=["tfidf", "word2vec", "fasttext", "sbert"])
        sp.add_argument("--model-dir")

    b = sub.add_parser("build", help="train the representation and index the catalogue")
    common(b)
    r = sub.add_parser("recommend", help="top-N similar products for an id or plain text")
    common(r)
    r.add_argument("--query", required=True)
    r.add_argument("--top-n", type=int, default=10)
    r.add_argument("--category", help="restrict results to one main category")
    r.add_argument("--format", choices=["table", "json", "csv"], default="table")
    r.add_argument("--out")
    e = sub.add_parser("evaluate", help="held-out comparison of the representations")
    common(e)
    e.add_argument("--queries", type=int, default=1500)
    e.add_argument("--models", nargs="*", default=["tfidf", "word2vec", "fasttext"])
    e.add_argument("--category-text", choices=["both", "with", "without"], default="both",
                   help="embed category text with the title, without it, or compare both")
    e.add_argument("--out", default=None, help="CSV path (default outputs/evaluation.csv)")
    d = sub.add_parser("dry-run", help="staged walkthrough of one query")
    common(d)
    d.add_argument("--query", required=True)
    d.add_argument("--top-n", type=int, default=5)
    sv = sub.add_parser("serve", help="start the FastAPI service and web UI")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    return p


def main() -> None:
    a = parser().parse_args()
    cfg = make_config(a)
    if a.cmd == "build":
        rec = ProductRecommender(cfg).fit(load_catalogue(cfg.data))
        rec.save()
    elif a.cmd in ("recommend", "dry-run"):
        rec = ProductRecommender.load(cfg.model_dir)
        if a.cmd == "dry-run":
            dry_run(rec, a.query, a.top_n)
        else:
            res = rec.recommend(a.query, a.top_n, **({"category": a.category} if a.category else {}))
            emit(res, a.format, a.out)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("product_similarity.api:app", host=a.host, port=a.port)
    elif a.cmd == "evaluate":
        table = compare_embedders(load_catalogue(cfg.data), cfg, tuple(a.models), n_queries=a.queries,
                                  category_settings={"both": (True, False), "with": (True,), "without": (False,)}[a.category_text])
        print("\n" + table.to_string(index=False))
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out or cfg.output_dir / "evaluation.csv", index=False)


if __name__ == "__main__":
    main()
