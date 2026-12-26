"""Unit tests. Run with: pytest -q   (uses tiny hand-made data; no real dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import clean_albums, load_clean, load_raw_albums, save_clean
from src.eda import plays_per_listener
from src.recommendation import (MusicRecommender, build_user_item_matrix, evaluate, ndcg_at_k,
                                precision_at_k, recall_at_k, train_test_split_by_user)
from src.make_synthetic import make_synthetic


def raw_df():
    return pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3, 3, 4],
        "rank": [1, 2, 3, 1, 2, 1, 2, 1],
        "album_name": ["OK Computer", " ok  computer", "Kid A", "Kid A", None, "Kid A", "Bad", "X"],
        "artist_name": ["Radiohead", "RADIOHEAD ", "Radiohead", "Radiohead", "Z", "Radiohead", "Q", "Y"],
        "playcount": [10, 5, 3, 4, 7, -2, 0, "abc"],
        "mbid": [None] * 8})


def test_cleaning_steps():
    df, rep = clean_albums(raw_df())
    # missing album (row 5), negative (-2), zero (0) and non-numeric ("abc") rows removed
    assert rep["rows_clean"] == len(df) == 3
    assert rep["duplicate_user_album_rows"] == 1
    ok = df[(df.user_id == 1) & (df.album_id == "radiohead || ok computer")].iloc[0]
    assert ok.playcount == 15 and ok.best_rank == 1              # duplicates aggregated
    assert np.isclose(ok.log_playcount, np.log1p(15))            # log1p feature
    assert (df.playcount > 0).all()


def test_user_item_matrix_uses_log1p():
    df, _ = clean_albums(raw_df())
    inter = build_user_item_matrix(df)
    i, j = inter.user_index[1], inter.item_index["radiohead || ok computer"]
    assert np.isclose(inter.matrix[i, j], np.log1p(15))


def test_metrics_hand_computed():
    recs, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert precision_at_k(recs, rel, 4) == 0.5
    assert np.isclose(recall_at_k(recs, rel, 4), 2 / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert np.isclose(ndcg_at_k(recs, rel, 4), dcg / ideal)


def test_split_has_no_leakage():
    df, _ = clean_albums(make_synthetic(n_users=50, n_albums=200, per_user=20))
    tr, te = train_test_split_by_user(df, 0.2, 5, seed=1)
    assert len(tr) + len(te) == len(df)
    merged = tr.merge(te, on=["user_id", "album_id"])
    assert merged.empty                                           # no user-album pair in both sets
    frac = te.groupby("user_id").size() / df.groupby("user_id").size()
    assert (frac.round(2) == 0.2).all()                           # exact 20% per user


def test_recommendations_exclude_seen_and_are_sorted():
    df, _ = clean_albums(make_synthetic(n_users=200, n_albums=300, per_user=20))
    rec = MusicRecommender(k_neighbors=20).fit(df)
    for method in ["cf", "popularity"]:
        r = rec.recommend_albums(5, 10, method)
        seen = set(rec.listening_history(5, 100)["album_name"])
        assert len(r) == 10 and not (set(r.album_name) & seen)
        assert list(r.score) == sorted(r.score, reverse=True)
        assert {"album_name", "artist_name", "score"} <= set(r.columns)


def test_cold_start_user_falls_back_to_popularity():
    df, _ = clean_albums(make_synthetic(n_users=100, n_albums=200, per_user=20))
    r = MusicRecommender(k_neighbors=10).fit(df).recommend_albums(10**9, 5, "cf")
    assert (r.method == "popularity").all() and len(r) == 5


def test_cf_beats_popularity_on_clustered_synthetic_data():
    df, _ = clean_albums(make_synthetic(n_users=600, n_albums=500, per_user=30))
    tr, te = train_test_split_by_user(df)
    res, _ = evaluate(tr, te, 10, 300)
    ndcg = res.set_index("model")["NDCG@10"]
    assert ndcg["Item-based CF"] > ndcg["Popularity"]


def test_user_sampling_is_deterministic_and_whole_users(tmp_path):
    p = tmp_path / "a.csv"; make_synthetic(n_users=300, n_albums=100, per_user=10).to_csv(p, index=False)
    a, b = load_raw_albums(p, 0.3), load_raw_albums(p, 0.3)
    assert a.equals(b) and 0 < a.user_id.nunique() < 300
    assert (a.groupby("user_id").size() == 10).all()              # profiles not cut


def test_names_like_na_and_none_are_kept(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("user_id,rank,album_name,artist_name,playcount,mbid\n1,1,NA,NAYEON,5,\n1,2,None,Meshuggah,4,\n1,3,,X,3,\n")
    df, rep = clean_albums(load_raw_albums(p))
    save_clean(df, rep, tmp_path / "c.csv.gz", tmp_path / "r.json")
    assert set(load_clean(tmp_path / "c.csv.gz").album_name) == {"NA", "None"}     # only the empty cell is missing
    assert rep["dropped_missing_essential"] == 1


def test_plays_per_listener_sums_over_albums():
    df = pd.DataFrame({"user_id": [1, 1, 2], "artist_name": ["A", "a", "A"], "playcount": [10, 20, 100]})
    r = plays_per_listener(df).iloc[0]
    assert (r.mean_plays, r.median_plays, r.albums_per_listener, r.n_listeners) == (65, 65, 1.5, 2)
