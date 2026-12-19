"""Generate a SYNTHETIC dataset with the same schema as csv-user_top_albums.csv.

ONLY for smoke-testing the code. Numbers computed from it are not real results.
"""
import numpy as np
import pandas as pd


def make_synthetic(n_users=1500, n_albums=1200, n_clusters=12, per_user=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cluster_of = rng.integers(0, n_clusters, n_albums)
    pop = rng.pareto(1.2, n_albums) + 1
    rows = []
    for u in range(1, n_users + 1):
        favs = rng.choice(n_clusters, 2, replace=False)
        w = pop * np.where(np.isin(cluster_of, favs), 8.0, 0.3)
        picks = rng.choice(n_albums, per_user, replace=False, p=w / w.sum())
        pcs = np.sort((rng.pareto(1.0, per_user) * 20 + 1).astype(int))[::-1]
        for r, (a, pc) in enumerate(zip(picks, pcs), 1):
            rows.append((u, r, f"Album {a}", f"Artist {a % 300}", int(pc), None if a % 3 else f"mbid-{a}"))
    return pd.DataFrame(rows, columns=["user_id", "rank", "album_name", "artist_name", "playcount", "mbid"])


if __name__ == "__main__":
    import sys
    make_synthetic().to_csv(sys.argv[1] if len(sys.argv) > 1 else "synthetic_albums.csv", index=False)
