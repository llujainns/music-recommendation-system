"""Exploratory data analysis: statistics + charts (saved as PNG into visualizations/)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BLUE, ORANGE = "#257de0", "#f47230"     # validated categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#efefef"


def _style():
    sns.set_theme(style="white")
    plt.rcParams.update({"axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 110, "font.size": 10,
                         "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def summary_stats(df: pd.DataFrame) -> dict:
    per_user = df.groupby("user_id").size()
    return {
        "n_users": int(df["user_id"].nunique()),
        "n_artists": int(df["artist_name"].str.casefold().nunique()),
        "n_albums": int(df["album_id"].nunique()),
        "n_interactions": int(len(df)),
        "total_playcount": int(df["playcount"].sum()),
        "playcount_mean": float(df["playcount"].mean()),
        "playcount_median": float(df["playcount"].median()),
        "playcount_p99": float(df["playcount"].quantile(0.99)),
        "playcount_max": int(df["playcount"].max()),
        "albums_per_user_mean": float(per_user.mean()),
        "albums_per_user_median": float(per_user.median()),
        "albums_per_user_min": int(per_user.min()),
        "albums_per_user_max": int(per_user.max()),
        "matrix_density": float(len(df) / (df["user_id"].nunique() * df["album_id"].nunique())),
    }


def top_artists(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    g = (df.assign(k=df["artist_name"].str.casefold())
           .groupby("k").agg(artist_name=("artist_name", lambda s: s.mode().iat[0]),
                             total_playcount=("playcount", "sum"), n_listeners=("user_id", "nunique")))
    return g.sort_values("total_playcount", ascending=False).head(n).reset_index(drop=True)


def plays_per_listener(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """For the top-n artists: how much one listener plays the artist, summed over ALL their albums in the list.

    mean >> median means a few heavy listeners pull the average up; albums_per_listener shows how much
    of the artist-level figure comes from having many albums rather than from replaying one album.
    """
    top = top_artists(df, n)
    d = df.assign(k=df["artist_name"].str.casefold())
    d = d[d["k"].isin(top["artist_name"].str.casefold())]
    per = d.groupby(["k", "user_id"])["playcount"].agg(["sum", "size"]).reset_index()
    g = per.groupby("k").agg(mean_plays=("sum", "mean"), median_plays=("sum", "median"),
                             albums_per_listener=("size", "mean"), n_listeners=("user_id", "size"))
    g["plays_per_album"] = d.groupby("k")["playcount"].mean()
    g.insert(0, "artist_name", top.set_index(top["artist_name"].str.casefold())["artist_name"])
    return g.sort_values("mean_plays", ascending=False).reset_index(drop=True).round(2)


def top_albums(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    g = (df.groupby("album_id").agg(album_name=("album_name", lambda s: s.mode().iat[0]),
                                    artist_name=("artist_name", lambda s: s.mode().iat[0]),
                                    total_playcount=("playcount", "sum"), n_listeners=("user_id", "nunique")))
    return g.sort_values("total_playcount", ascending=False).head(n).reset_index(drop=True)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=130, facecolor="white"); plt.close(fig)


def _hbar(ax, labels, values, color=BLUE, xlabel="Total playcount"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=color, height=0.65)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:,.0f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, max(values) * 1.15)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def _trunc(s, n=38):
    return s if len(s) <= n else s[: n - 1] + "…"


def plot_top_artists(df, path, n=10):
    _style(); t = top_artists(df, n)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    _hbar(ax, [_trunc(a) for a in t["artist_name"]], t["total_playcount"])
    ax.set_title(f"Top {n} artists by total playcount", loc="left", fontweight="bold")
    _save(fig, path)


def plot_top_albums(df, path, n=10):
    _style(); t = top_albums(df, n)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _hbar(ax, [_trunc(f"{a} – {b}", 46) for a, b in zip(t["album_name"], t["artist_name"])],
          t["total_playcount"])
    ax.set_title(f"Top {n} albums by total playcount", loc="left", fontweight="bold")
    _save(fig, path)


def plot_playcount_distribution(df, path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["playcount"].clip(upper=df["playcount"].quantile(0.99)), bins=50, color=BLUE)
    axes[0].set_title("Playcount (clipped at 99th pct)", loc="left", fontweight="bold")
    axes[0].set_xlabel("playcount"); axes[0].set_ylabel("user-album pairs")
    axes[1].hist(df["log_playcount"], bins=50, color=ORANGE)
    axes[1].set_title("log1p(playcount)", loc="left", fontweight="bold")
    axes[1].set_xlabel("log1p(playcount)")
    _save(fig, path)


def plot_user_activity(df, path):
    _style()
    per_user = df.groupby("user_id").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(per_user, bins=min(50, max(5, per_user.nunique())), color=BLUE)
    ax.axvline(per_user.median(), color=INK, lw=1.2, ls="--")
    ax.text(per_user.median(), ax.get_ylim()[1] * 0.95, f"  median = {per_user.median():.0f}", fontsize=9)
    ax.set_xlabel("distinct albums per user"); ax.set_ylabel("users")
    ax.set_title("User listening activity", loc="left", fontweight="bold")
    _save(fig, path)


def plot_popularity_longtail(df, path):
    _style()
    tot = df.groupby("album_id")["playcount"].sum().sort_values(ascending=False).to_numpy()
    cum = np.cumsum(tot) / tot.sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum * 100, color=BLUE, lw=2)
    ax.set_xlabel("% of albums (most popular first)"); ax.set_ylabel("% of all listening")
    ax.set_title("Popularity concentration", loc="left", fontweight="bold")
    _save(fig, path)


def plot_model_comparison(results: pd.DataFrame, path, k=10):
    _style()
    metrics = [c for c in results.columns if c.endswith(f"@{k}")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(metrics)); w = 0.36
    for i, (name, color) in enumerate(zip(results["model"], [ORANGE, BLUE])):
        vals = results.loc[results["model"] == name, metrics].iloc[0].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.04, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(metrics); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False); ax.set_title("Popularity vs Item-based CF", loc="left", fontweight="bold")
    _save(fig, path)
