"""Data loading and cleaning for the Last.fm album-listening dataset.

Input columns : user_id, rank, album_name, artist_name, playcount, mbid
Output columns: user_id, artist, album, album_id, artist_name, album_name,
                playcount, log_playcount, best_rank, mbid

Every step records how many rows it touched in a `report` dict so that the
cleaning is fully documented with *actual* numbers (see results/cleaning_report.json).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = ["user_id", "rank", "album_name", "artist_name", "playcount", "mbid"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _user_in_sample(user_ids: pd.Series, fraction: float) -> pd.Series:
    """Deterministic user sampling: hash the integer id, keep `fraction` of users.

    Sampling by *user* (never by row) keeps each user's profile intact.
    """
    h = (user_ids.astype("int64") * 2654435761) % 1_000_003
    return h < int(fraction * 1_000_003)


def load_raw_albums(path: str | Path, user_fraction: float = 1.0,
                    chunksize: int = 1_000_000, nrows: int | None = None) -> pd.DataFrame:
    """Read the albums CSV in chunks, optionally keeping only a fraction of users."""
    parts = []
    # keep_default_na=False: "NA", "None", "null" are real album/artist names; only empty cells are missing
    reader = pd.read_csv(path, chunksize=chunksize, nrows=nrows, dtype={"mbid": "string"},
                         keep_default_na=False, na_values=[""])
    for chunk in reader:
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        uid = pd.to_numeric(chunk["user_id"], errors="coerce")
        if user_fraction < 1.0:
            mask = uid.notna() & _user_in_sample(uid.fillna(0), user_fraction)
            chunk = chunk[mask]
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_COLUMNS)


# --------------------------------------------------------------------------- #
# Cleaning helpers
# --------------------------------------------------------------------------- #
def standardize_name(s: pd.Series) -> pd.Series:
    """Unicode-normalise (NFKC), collapse whitespace and strip. Case is kept for display."""
    def _f(x):
        if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
            return x
        x = unicodedata.normalize("NFKC", str(x))
        return re.sub(r"\s+", " ", x).strip()
    return s.map(_f)


def name_key(s: pd.Series) -> pd.Series:
    """Case-insensitive matching key ('Radiohead ' and 'radiohead' collapse together)."""
    return s.str.casefold()


# --------------------------------------------------------------------------- #
# Main cleaning function
# --------------------------------------------------------------------------- #
def clean_albums(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw album table. Returns (clean_df, report)."""
    report: dict = {"rows_raw": int(len(df))}
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    report["columns"] = list(df.columns)
    report["missing_before"] = {c: int(v) for c, v in df.isna().sum().items()}

    # 6. numeric dtypes (invalid strings become NaN and are handled below)
    for col in ["user_id", "rank", "playcount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. missing values: user/album/artist/playcount are essential; mbid is optional.
    for col in ["album_name", "artist_name"]:
        df[col] = standardize_name(df[col].astype("string"))
        df.loc[df[col].fillna("") == "", col] = pd.NA          # empty string == missing
    essential = ["user_id", "album_name", "artist_name", "playcount"]
    before = len(df)
    df = df.dropna(subset=essential)
    report["dropped_missing_essential"] = int(before - len(df))

    # 7. invalid / negative playcounts (zero carries no listening signal, so it is dropped too)
    before = len(df)
    df = df[df["playcount"] > 0]
    report["dropped_nonpositive_playcount"] = int(before - len(df))

    df["user_id"] = df["user_id"].astype("int64")
    df["playcount"] = df["playcount"].astype("int64")
    df["rank"] = df["rank"].astype("float64")

    # 5. standardise names -> matching keys; an album is identified by (artist, album)
    df["artist_key"] = name_key(df["artist_name"])
    df["album_key"] = name_key(df["album_name"])
    df["album_id"] = df["artist_key"] + " || " + df["album_key"]

    # 4. duplicate user-album interactions: aggregate (sum playcount, best = lowest rank)
    before = len(df)
    dup = int(df.duplicated(["user_id", "album_id"]).sum())
    agg = (df.sort_values("playcount", ascending=False)
             .groupby(["user_id", "album_id"], sort=False)
             .agg(artist_name=("artist_name", "first"),
                  album_name=("album_name", "first"),
                  playcount=("playcount", "sum"),
                  best_rank=("rank", "min"),
                  mbid=("mbid", "first"))
             .reset_index())
    report["duplicate_user_album_rows"] = dup
    report["rows_after_aggregation"] = int(len(agg))
    report["rows_merged_by_aggregation"] = int(before - len(agg))

    # 8. transformed listening feature
    agg["log_playcount"] = np.log1p(agg["playcount"])

    # A single display name per album_id across users (most common spelling)
    agg = agg[["user_id", "album_id", "artist_name", "album_name",
               "playcount", "log_playcount", "best_rank", "mbid"]]
    report["rows_clean"] = int(len(agg))
    report["n_users"] = int(agg["user_id"].nunique())
    report["n_albums"] = int(agg["album_id"].nunique())
    report["n_artists"] = int(agg["artist_name"].str.casefold().nunique())
    return agg.reset_index(drop=True), report


def save_clean(df: pd.DataFrame, report: dict, out_csv: str | Path, out_report: str | Path) -> None:
    out_csv, out_report = Path(out_csv), Path(out_report)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False))


def load_clean(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"mbid": "string"}, keep_default_na=False, na_values=[""])
