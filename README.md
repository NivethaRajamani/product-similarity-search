# Product Recommendation Similarity System

Given a product (catalogue ID **or** plain text) return the top-N most semantically similar products,
with cosine similarity scores. Built for the Acme Retail technical assessment (AR-ML-2026-006) on the
Amazon-Products-50k catalogue.

## Quick start
```bash
pip install -r requirements.txt
# put Amazon-Products-50k.csv in data/
python main.py build                                        # ~2-3 min on CPU; saves models/recommender.joblib
python main.py recommend --query P00005 --top-n 10          # by catalogue id
python main.py recommend --query "wireless bluetooth earphones with mic" --format json
python main.py recommend --query "sunglases for men" --category accessories --format csv --out outputs/recs.csv
python main.py dry-run --query P00005                       # staged walkthrough for the video
python main.py evaluate --queries 1000                      # TF-IDF vs Word2Vec vs FastText (~6 min)
python main.py serve                                        # FastAPI + web UI on http://127.0.0.1:8000 (docs at /docs)
pytest                                                      # tests
```
Another catalogue: `python main.py build --data my.csv --id-col sku --title-col title --description-col desc --category-cols category`.

## Architecture
```
src/product_similarity/
  config.py         all tunables (schema, preprocessing, model, search)
  data_loader.py    CSV/JSON load, drop unusable rows, coerce prices/ratings ("Get", "FREE" -> NaN)
  preprocessing.py  normalise -> tokenise -> stop-words / retail noise / model codes -> product document
  embeddings/       tfidf (baseline) | word2vec | fasttext (default) | sbert (optional, pre-trained)
  similarity.py     cosine scores (dense or sparse) + O(N) top-N selection
  recommender.py    fit / index / recommend_by_id / recommend_by_text / save / load
  evaluation.py     held-out split, Precision@K, typo-robustness
  dry_run.py        stage-by-stage trace of one query
  api.py            FastAPI service; static/index.html is the web UI it serves
main.py (CLI)  tests/
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /recommend` | body `{"query": "P00005" or "text", "top_n": 10, "category": null}` |
| `GET /recommend/{product_id}?top_n=10` | by catalogue id |
| `GET /products?q=redmi` | find catalogue products by name |
| `GET /categories`, `GET /health` | metadata |

```bash
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" -d '{"query":"cotton kurta for women","top_n":5}'
```

## Method
1. **Document** = title + sub-category + main-category (this catalogue has no description; if your data does, set `description_col`).
2. **Clean**: lowercase, `men's`->`men`, drop stop-words, "pack/pcs/combo", and model codes like `p188br1f`; keep useful tokens like `128gb`, `4k`.
3. **Represent**: FastText skip-gram trained on the catalogue; a product vector is the **IDF-weighted average of unit word vectors**, minus the first principal component (SIF), then L2-normalised.
4. **Rank**: cosine similarity (a dot product on unit vectors) against all products, top-N, excluding the query itself and duplicate titles.
5. **Unseen products/words**: text queries use the same pipeline. FastText builds vectors from character n-grams, so typos and new brands still work; Word2Vec skips unknown words.

## Results (held-out: trained on 80 %, 1000 queries from the unseen 20 %)
Proxy label = shared category (noisy). "Title only" removes category text from the documents and is the fairer number.

| Embedder | Text | P@10 sub | P@10 main | P@10 sub (30 % typos) |
|---|---|---|---|---|
| TF-IDF | title only | 0.535 | 0.768 | 0.499 |
| Word2Vec | title only | 0.557 | 0.788 | 0.534 |
| FastText | title only | 0.544 | 0.777 | 0.519 |
| TF-IDF | title + category | 0.543 | 0.777 | 0.510 |
| Word2Vec | title + category | 0.588 | 0.810 | 0.569 |
| FastText | title + category | 0.580 | 0.802 | 0.543 |

Honest reading: both dense models beat TF-IDF, but Word2Vec and FastText are within noise of each other
on this proxy metric (about +/-0.01). FastText is the default because of the failure case the metric does not
capture: a query made only of unseen/misspelled words (`sunglases`) returns sensible sunglasses with FastText,
while Word2Vec has no vector at all and returns arbitrary items at similarity 0. Category labels are noisy
(e.g. a watch strap filed under "Strollers & Prams"), so absolute precision is capped well below 1.

## Limits and next steps
* Titles are short and there are no descriptions, so context is thin; brand tokens can dominate (a Redmi query favours Redmi).
* Brute-force cosine over 50k x 100 floats is milliseconds; for millions of items swap in FAISS/HNSW inside `similarity.py`.
* Set `--model sbert` (needs `sentence-transformers`, internet once) to compare a pre-trained transformer; disclose it in your write-up.
* Add click/co-purchase data for a human-grounded relevance metric.

## Video outline (required by the brief)
1. Approach and why: meaning-based embeddings beat keyword matching (show TF-IDF limits).
2. Internals: preprocessing -> embedding -> cosine/ranking (walk the module table above).
3. Live `python main.py dry-run --query <id>` and narrate each STAGE; then a typo query and the evaluation table.
