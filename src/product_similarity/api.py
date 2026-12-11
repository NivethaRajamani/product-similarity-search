"""FastAPI service + web UI.

  uvicorn product_similarity.api:app --app-dir src --reload      (or: python main.py serve)
  UI:   http://127.0.0.1:8000/        Interactive API docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Config
from .recommender import ProductRecommender

STATIC = Path(__file__).parent / "static"
state: dict[str, ProductRecommender] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["rec"] = ProductRecommender.load(Config().model_dir)   # loaded once at start-up
    except FileNotFoundError:
        pass                                                         # endpoints answer 503 until `build` is run
    yield
    state.clear()


app = FastAPI(title="Product Recommendation Similarity API", version="1.0.0", lifespan=lifespan)


def rec() -> ProductRecommender:
    if "rec" not in state:
        raise HTTPException(503, "Model not loaded. Run `python main.py build` first.")
    return state["rec"]


def to_records(df: pd.DataFrame) -> list[dict]:
    return df.astype(object).where(df.notna(), None).to_dict("records")


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Catalogue id (e.g. P00005) or plain product text")
    top_n: int = Field(10, ge=1, le=50)
    category: Optional[str] = Field(None, description="Restrict to one main category")


@app.get("/health")
def health():
    r = rec()
    return {"status": "ok", "products": len(r.catalogue), "embedder": r.embedder.name}


@app.get("/categories")
def categories() -> list[str]:
    r = rec()
    return sorted(r.catalogue[r.cfg.data.category_cols[-1]].unique())


@app.get("/products")
def find_products(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=100)):
    """Look up catalogue products by name, to pick a query product."""
    r = rec()
    d = r.cfg.data
    hit = r.catalogue[r.catalogue[d.title_col].str.contains(q, case=False, regex=False)].head(limit)
    return to_records(hit[[d.id_col, d.title_col, *d.category_cols]])


@app.post("/recommend")
def recommend(req: RecommendRequest):
    r = rec()
    kw = {"category": req.category} if req.category else {}
    try:
        res = r.recommend(req.query, req.top_n, **kw)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"query": req.query, "by": "id" if req.query.strip() in r._id_to_row else "text",
            "results": to_records(res)}


@app.get("/recommend/{product_id}")
def recommend_by_id(product_id: str, top_n: int = Query(10, ge=1, le=50)):
    try:
        return {"query": product_id, "by": "id", "results": to_records(rec().recommend_by_id(product_id, top_n))}
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]))


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
