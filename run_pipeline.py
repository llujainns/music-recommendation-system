"""End-to-end pipeline: clean -> EDA -> evaluate -> examples. Writes data/, results/, visualizations/.

Usage:
    python run_pipeline.py --raw data/csv-user_top_albums.csv --user-fraction 0.05
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src import eda
from src.preprocessing import clean_albums, load_raw_albums, save_clean
from src.recommendation import MusicRecommender, evaluate, train_test_split_by_user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/csv-user_top_albums.csv")
    ap.add_argument("--user-fraction", type=float, default=0.05, help="share of users to keep (1.0 = all)")
    ap.add_argument("--max-eval-users", type=int, default=5000)
    ap.add_argument("--k-neighbors", type=int, default=50)
    ap.add_argument("--min-item-listeners", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    out = Path(a.out)

    print("1/4 loading + cleaning ...")
    raw = load_raw_albums(a.raw, a.user_fraction)
    df, rep = clean_albums(raw)
    rep["user_fraction_sampled"] = a.user_fraction
    save_clean(df, rep, out / "data/albums_clean.csv.gz", out / "results/cleaning_report.json")

    print("2/4 EDA ...")
    stats = eda.summary_stats(df)
    (out / "results/eda_summary.json").write_text(json.dumps(stats, indent=2))
    eda.top_artists(df).to_csv(out / "results/top_artists.csv", index=False)
    eda.top_albums(df).to_csv(out / "results/top_albums.csv", index=False)
    v = out / "visualizations"
    eda.plot_top_artists(df, v / "top_artists.png"); eda.plot_top_albums(df, v / "top_albums.png")
    eda.plot_playcount_distribution(df, v / "playcount_distribution.png")
    eda.plot_user_activity(df, v / "user_activity.png"); eda.plot_popularity_longtail(df, v / "popularity_longtail.png")

    print("3/4 evaluation (80/20 user-level split) ...")
    train, test = train_test_split_by_user(df, 0.2, 5, a.seed)
    res, rec = evaluate(train, test, 10, a.max_eval_users, a.seed, a.k_neighbors, a.min_item_listeners)
    res.to_csv(out / "results/evaluation_results.csv", index=False)
    eda.plot_model_comparison(res, v / "model_comparison.png")
    (out / "results/split_info.json").write_text(json.dumps(
        {"train_rows": len(train), "test_rows": len(test), "test_fraction": len(test) / len(df),
         "users_with_test": int(test["user_id"].nunique())}, indent=2))

    print("4/4 example recommendations (model refit on ALL cleaned data) ...")
    full = MusicRecommender(a.k_neighbors, a.min_item_listeners).fit(df)
    users = df.groupby("user_id").size().sort_values(ascending=False).index
    examples = [users[0], users[len(users) // 2], users[-1]]
    rows = []
    for u in examples:
        for m in ["popularity", "cf"]:
            r = full.recommend_albums(u, 10, m); r.insert(0, "user_id", u); rows.append(r)
    pd.concat(rows).to_csv(out / "results/example_recommendations.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
