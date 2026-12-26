"""Popularity baseline + Item-Based Collaborative Filtering for album recommendation.

Everything is *album-level* (the dataset has no track-level user data in the albums table).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
def sparse_cosine_similarity(A, B):
    A = A.tocsr().astype(np.float64)
    B = B.tocsr().astype(np.float64)

    dot = A @ B.T

    norm_a = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    norm_b = np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel())

    denominator = norm_a[:, None] * norm_b[None, :]

    result = np.zeros(dot.shape, dtype=np.float64)
    np.divide(
        dot.toarray(),
        denominator,
        out=result,
        where=denominator > 0
    )

    return result


# --------------------------------------------------------------------------- #
# User-item matrix
# --------------------------------------------------------------------------- #
@dataclass
class Interactions:
    """Sparse user x album matrix (values = log1p(playcount)) with id mappings."""
    matrix: sp.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_index: dict = field(default_factory=dict)
    item_index: dict = field(default_factory=dict)

    def __post_init__(self):
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {a: i for i, a in enumerate(self.item_ids)}


def build_user_item_matrix(df: pd.DataFrame, user_ids=None, item_ids=None) -> Interactions:
    """Rows = users, columns = albums, values = log1p(playcount)."""
    if user_ids is None:
        user_ids = np.sort(df["user_id"].unique())
    if item_ids is None:
        item_ids = np.sort(df["album_id"].unique())
    u_idx = {u: i for i, u in enumerate(user_ids)}
    i_idx = {a: i for i, a in enumerate(item_ids)}
    d = df[df["user_id"].isin(u_idx) & df["album_id"].isin(i_idx)]
    rows = d["user_id"].map(u_idx).to_numpy()
    cols = d["album_id"].map(i_idx).to_numpy()
    vals = np.log1p(d["playcount"].to_numpy(dtype="float64"))
    m = sp.csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    return Interactions(m, np.asarray(user_ids), np.asarray(item_ids))


def album_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """album_id -> display album/artist + total listening counts."""
    g = df.groupby("album_id").agg(album_name=("album_name", lambda s: s.mode().iat[0]),
                                   artist_name=("artist_name", lambda s: s.mode().iat[0]),
                                   total_playcount=("playcount", "sum"),
                                   n_listeners=("user_id", "nunique"))
    return g


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class PopularityRecommender:
    """Baseline: rank albums by total raw playcount in the training data."""

    def fit(self, train_df: pd.DataFrame, inter: Interactions):
        totals = train_df.groupby("album_id")["playcount"].sum()
        self.inter = inter
        self.scores_ = totals.reindex(inter.item_ids).fillna(0).to_numpy(dtype="float64")
        return self

    def score_user(self, user_row: sp.csr_matrix) -> np.ndarray:
        return self.scores_.copy()


class ItemCFRecommender:
    """Item-based CF: cosine similarity between album columns of the user-item matrix.

    score(u, j) = sum_i  x_ui * sim(i, j)   over albums i the user has listened to.
    Similarities are pruned to the `k_neighbors` most similar albums per album to keep the
    model sparse and memory-safe; the diagonal is removed.
    """

    def __init__(self, k_neighbors: int = 50, block_size: int = 500):
        self.k_neighbors = k_neighbors
        self.block_size = block_size

    def fit(self, train_df: pd.DataFrame, inter: Interactions):
        self.inter = inter
        X = inter.matrix.tocsc()                      # users x items
        n_items = X.shape[1]
        XT = X.T.tocsr()                              # items x users
        rows, cols, vals = [], [], []
        for start in range(0, n_items, self.block_size):
            stop = min(start + self.block_size, n_items)
            block = sparse_cosine_similarity(XT[start:stop], XT)
            for r in range(block.shape[0]):
                block[r, start + r] = 0.0             # no self-similarity
            k = min(self.k_neighbors, n_items - 1)
            if k <= 0:
                continue
            top = np.argpartition(-block, k - 1, axis=1)[:, :k]
            for r in range(block.shape[0]):
                v = block[r, top[r]]
                keep = v > 0
                rows.append(np.full(keep.sum(), start + r))
                cols.append(top[r][keep])
                vals.append(v[keep])
        S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_items, n_items))
        self.similarity_ = S
        return self

    def score_user(self, user_row: sp.csr_matrix) -> np.ndarray:
        return (user_row @ self.similarity_.T).toarray().ravel()  # sum_i x_ui * S[j, i]


# --------------------------------------------------------------------------- #
# High-level facade: recommend_albums(user_id, top_n)
# --------------------------------------------------------------------------- #
class MusicRecommender:
    """Fits both models on a (cleaned) interaction table and serves recommendations."""

    def __init__(self, k_neighbors: int = 50, min_item_listeners: int = 2):
        self.k_neighbors = k_neighbors
        self.min_item_listeners = min_item_listeners

    def fit(self, df: pd.DataFrame) -> "MusicRecommender":
        listeners = df.groupby("album_id")["user_id"].nunique()
        keep_items = listeners[listeners >= self.min_item_listeners].index
        self.train_df_ = df
        self.catalog_ = album_catalog(df)
        model_df = df[df["album_id"].isin(keep_items)]
        self.inter_ = build_user_item_matrix(model_df, user_ids=np.sort(df["user_id"].unique()),
                                             item_ids=np.sort(keep_items.to_numpy()))
        self.cf_ = ItemCFRecommender(self.k_neighbors).fit(model_df, self.inter_)
        self.pop_ = PopularityRecommender().fit(model_df, self.inter_)
        return self

    def recommend_albums(self, user_id, top_n: int = 10, method: str = "cf") -> pd.DataFrame:
        """Return top_n albums (name, artist, score) the user has NOT listened to yet."""
        model = {"cf": self.cf_, "popularity": self.pop_}[method]
        if user_id not in self.inter_.user_index:
            # cold-start user -> fall back to popularity
            model, method = self.pop_, "popularity"
            row = sp.csr_matrix((1, self.inter_.matrix.shape[1]))
        else:
            row = self.inter_.matrix[self.inter_.user_index[user_id]]
        scores = model.score_user(row)
        scores[row.indices] = -np.inf                       # exclude already-listened albums
        top = _top_k(scores, top_n)
        top = top[np.isfinite(scores[top]) & (scores[top] > 0)]
        ids = self.inter_.item_ids[top]
        cat = self.catalog_.loc[ids]
        return pd.DataFrame({"album_name": cat["album_name"].to_numpy(),
                             "artist_name": cat["artist_name"].to_numpy(),
                             "score": scores[top], "method": method}).reset_index(drop=True)

    def listening_history(self, user_id, top_n: int = 10) -> pd.DataFrame:
        h = self.train_df_[self.train_df_["user_id"] == user_id]
        return (h.sort_values("playcount", ascending=False)
                 .head(top_n)[["album_name", "artist_name", "playcount"]].reset_index(drop=True))


def select_example_users(df: pd.DataFrame) -> dict:
    """Five users spread over listening volume (total playcount), deterministic: {label: user_id}.

    Nearly every profile has exactly 50 albums, so the number of albums cannot rank users. The very top is
    avoided: some of those accounts look automated (many albums with ~31,000 plays each).
    """
    tot = df.groupby("user_id")["playcount"].sum().reset_index().sort_values(["playcount", "user_id"])
    ids = tot["user_id"].to_numpy()
    labels = {"90th percentile": 0.90, "75th percentile": 0.75, "median listener": 0.5,
              "25th percentile": 0.25, "10th percentile": 0.10}
    return {k: int(ids[round(q * (len(ids) - 1))]) for k, q in labels.items()}


def export_examples(rec: MusicRecommender, df: pd.DataFrame, out_dir, top_n: int = 10) -> None:
    """Write example_recommendations.csv and example_history.csv for the example users."""
    recs, hist = [], []
    for label, u in select_example_users(df).items():
        for m in ["popularity", "cf"]:
            r = rec.recommend_albums(u, top_n, m); r.insert(0, "user_id", u); recs.append(r)
        h = rec.listening_history(u, 5); h.insert(0, "user_id", u); h.insert(1, "label", label); hist.append(h)
    pd.concat(recs).to_csv(f"{out_dir}/example_recommendations.csv", index=False)
    pd.concat(hist).to_csv(f"{out_dir}/example_history.csv", index=False)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


# --------------------------------------------------------------------------- #
# Evaluation (user-level 80/20 split, no leakage)
# --------------------------------------------------------------------------- #
def train_test_split_by_user(df: pd.DataFrame, test_size: float = 0.2, min_interactions: int = 5,
                             seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user: hold out ~20% of that user's albums for testing, rest is training.

    Users with fewer than `min_interactions` albums are kept in training only.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    counts = df.groupby("user_id")["album_id"].transform("size")
    eligible = counts >= min_interactions
    r = pd.Series(rng.random(len(df)), index=df.index)
    # rank within user by random key -> exact per-user proportion
    pos = r.groupby(df["user_id"]).rank(method="first")
    n_test = np.maximum(1, np.round(counts * test_size)).astype(int)
    is_test = eligible & (pos <= n_test)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def precision_at_k(recs: list, relevant: set, k: int) -> float:
    return sum(1 for r in recs[:k] if r in relevant) / k


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    return sum(1 for r in recs[:k] if r in relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(recs[:k]) if r in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(train_df: pd.DataFrame, test_df: pd.DataFrame, k: int = 10, max_users: int | None = 5000,
             seed: int = 42, k_neighbors: int = 50, min_item_listeners: int = 2) -> tuple[pd.DataFrame, MusicRecommender]:
    """Fit on train only, then score both models on each user's held-out albums."""
    rec = MusicRecommender(k_neighbors, min_item_listeners).fit(train_df)
    test_sets = test_df.groupby("user_id")["album_id"].apply(set)
    users = test_sets.index.to_numpy()
    if max_users and len(users) > max_users:
        users = np.random.default_rng(seed).choice(users, max_users, replace=False)
    item_ids = rec.inter_.item_ids
    rows = []
    for method in ["popularity", "cf"]:
        model = {"cf": rec.cf_, "popularity": rec.pop_}[method]
        P, R, N = [], [], []
        for u in users:
            row = rec.inter_.matrix[rec.inter_.user_index[u]]
            scores = model.score_user(row)
            scores[row.indices] = -np.inf
            top = _top_k(scores, k)
            recs = list(item_ids[top])
            rel = test_sets[u]
            P.append(precision_at_k(recs, rel, k)); R.append(recall_at_k(recs, rel, k))
            N.append(ndcg_at_k(recs, rel, k))
        rows.append({"model": "Popularity" if method == "popularity" else "Item-based CF",
                     f"Precision@{k}": np.mean(P), f"Recall@{k}": np.mean(R), f"NDCG@{k}": np.mean(N),
                     "n_users_evaluated": len(users)})
    return pd.DataFrame(rows), rec
