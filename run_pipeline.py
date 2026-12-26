"""End-to-end pipeline: clean -> EDA -> evaluate -> examples. Writes data/, results/, visualizations/.

Usage:
    python run_pipeline.py --raw data/csv-user_top_albums.csv --user-fraction 0.05
"""
import argparse
import json
from pathlib import Path

from src import eda
from src.preprocessing import clean_albums, load_clean, load_raw_albums, save_clean
from src.recommendation import MusicRecommender, evaluate, export_examples, train_test_split_by_user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="raw CSV to clean first; omit to reuse the file given by --data")
    ap.add_argument("--user-fraction", type=float, default=0.05)
    ap.add_argument("--data", default="data/albums_clean.csv.gz")
    ap.add_argument("--max-eval-users", type=int, default=5000)
    ap.add_argument("--k-neighbors", type=int, default=50)
    ap.add_argument("--min-item-listeners", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "visualizations").mkdir(parents=True, exist_ok=True)

    if a.raw:
        print("0/4 cleaning raw data ...")
        clean, report = clean_albums(load_raw_albums(a.raw, a.user_fraction))
        report["user_fraction_sampled"] = a.user_fraction
        save_clean(clean, report, a.data, out / "results/cleaning_report.json")

    print("1/4 loading cleaned data ...")
    df = load_clean(a.data)

    print(f"Loaded {len(df):,} rows")
    print(f"Users: {df['user_id'].nunique():,}")
    print(f"Albums: {df['album_id'].nunique():,}")

    print("2/4 EDA ...")
    stats = eda.summary_stats(df)
    (out / "results/eda_summary.json").write_text(json.dumps(stats, indent=2))
    eda.top_artists(df).to_csv(out / "results/top_artists.csv", index=False)
    eda.plays_per_listener(df).to_csv(out / "results/plays_per_listener.csv", index=False)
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
    export_examples(full, df, out / "results")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
