import numpy as np
import pandas as pd
import pytest

from product_similarity import Config, ProductRecommender
from product_similarity.data_loader import load_catalogue
from product_similarity.preprocessing import TextPreprocessor
from product_similarity.similarity import cosine_scores, top_n

ROWS = [
    ("P1", "Sony Wireless Bluetooth Headphones with Mic", "Headphones", "tv, audio & cameras"),
    ("P2", "Boat Bluetooth Wireless Earphones Neckband with Mic", "Headphones", "tv, audio & cameras"),
    ("P3", "JBL Wired Earphones with Mic Black", "Headphones", "tv, audio & cameras"),
    ("P4", "Women's Cotton Straight Kurta Blue", "Ethnic Wear", "women's clothing"),
    ("P5", "Women's Cotton Kurta with Palazzo Set", "Ethnic Wear", "women's clothing"),
    ("P6", "Fastrack Oval Unisex Sunglasses Black", "Sunglasses", "accessories"),
    ("P7", "Ray Round Sunglasses for Men UV Protection", "Sunglasses", "accessories"),
    ("P8", "Men's Running Shoes Lightweight Mesh", "Sports Shoes", "men's shoes"),
]


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "cat.csv"
    df = pd.DataFrame(ROWS * 6, columns=["catalogue_id", "name", "sub_category", "main_category"])
    df["catalogue_id"] = [f"{r[0]}_{i}" for i, r in enumerate(ROWS * 6)]
    df["name"] = [r[1] + (f" v{i}" if i >= 8 else "") for i, r in enumerate(ROWS * 6)]
    df.loc[0, "name"] = ""                     # unusable row
    df["ratings"] = "Get"                      # junk numeric
    df.to_csv(p, index=False)
    return p


@pytest.fixture(scope="module")
def rec(csv_path):
    cfg = Config()
    cfg.model.min_count, cfg.model.epochs, cfg.model.workers, cfg.model.vector_size = 1, 30, 1, 32
    cfg.search.exclude_duplicate_titles = False
    return ProductRecommender(cfg).fit(load_catalogue(cfg.data, csv_path))


def test_preprocessing():
    p = TextPreprocessor()
    assert p.tokenize("Men's Slim Jeans (P188BR1F|Pink & Black) - Pack of 1") == [
        "men", "slim", "jeans", "pink", "black"]
    assert p.clean(None) == "" and p.clean(float("nan")) == ""


def test_loader_drops_bad_rows_and_coerces(csv_path):
    df = load_catalogue(Config().data, csv_path)
    assert (df["name"] != "").all() and len(df) == 47
    assert df["ratings"].isna().all()


def test_missing_columns_error(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing required"):
        load_catalogue(Config().data, p)


def test_top_n_sorted_and_exclusion():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert list(top_n(s, 2)) == [1, 3]
    assert list(top_n(s, 2, exclude=np.array([False, True, False, False]))) == [3, 2]


def test_cosine_of_unit_vectors():
    m = np.eye(3, dtype="float32")
    assert cosine_scores(m, np.array([1, 0, 0]))[0] == 1.0


def test_results_ranked_and_related(rec):
    res = rec.recommend_by_text("bluetooth wireless earphones", 5)
    assert res["similarity"].is_monotonic_decreasing
    assert (res["sub_category"] == "Headphones").mean() >= 0.8


def test_query_by_id_excludes_itself(rec):
    pid = rec.catalogue["catalogue_id"].iloc[3]
    res = rec.recommend(pid, 5)
    assert pid not in set(res["catalogue_id"]) and len(res) == 5


def test_unseen_words_do_not_crash(rec):
    res = rec.recommend_by_text("sunglasess zzzunseenbrand", 3)    # typo + unknown brand
    assert len(res) == 3


def test_empty_query_raises(rec):
    with pytest.raises(ValueError):
        rec.recommend_by_text("   ", 3)


def test_save_load_roundtrip(rec, tmp_path):
    rec.save(tmp_path)
    again = ProductRecommender.load(tmp_path)
    a, b = rec.recommend_by_text("kurta", 3), again.recommend_by_text("kurta", 3)
    assert list(a["catalogue_id"]) == list(b["catalogue_id"])


def test_api(rec):
    from fastapi.testclient import TestClient
    from product_similarity import api
    with TestClient(api.app) as client:
        api.state["rec"] = rec
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/recommend", json={"query": "bluetooth earphones", "top_n": 3})
        assert r.status_code == 200 and len(r.json()["results"]) == 3
        pid = rec.catalogue["catalogue_id"].iloc[3]
        assert client.get(f"/recommend/{pid}").json()["by"] == "id"
        assert client.get("/recommend/NOPE").status_code == 404
        assert client.post("/recommend", json={"query": "   "}).status_code in (422,)
        assert client.get("/").status_code == 200
