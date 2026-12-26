"""Data-quality audit of the FULL raw albums CSV (all users, before sampling).

Run once:   python -m src.audit_full --raw data/csv-user_top_albums.csv
Writes results/full_dataset_audit.json. Uses the same name rules as src/preprocessing.py.
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import pyarrow.csv as pc


def _norm(x: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", x)).strip()


def audit(path) -> dict:
    df = pc.read_csv(
        path, parse_options=pc.ParseOptions(newlines_in_values=True),
        convert_options=pc.ConvertOptions(strings_can_be_null=False, column_types={
            "album_name": "string", "artist_name": "string", "mbid": "string"})).to_pandas()
    rep = {"rows_raw": len(df), "n_users": df["user_id"].nunique(),
           "missing_user_album_artist": int((df["album_name"].eq("") | df["artist_name"].eq("")).sum()),
           "nonpositive_playcount": int((df["playcount"] <= 0).sum()),
           "mbid_missing": int(df["mbid"].eq("").sum()),
           "exact_duplicates": int(df.duplicated(["user_id", "album_name", "artist_name"]).sum()),
           "playcount_mean": float(df["playcount"].mean())}
    # Normalise each distinct name once, then map back through category codes.
    for col in ["album_name", "artist_name"]:
        cat = df[col].astype("category").cat
        names = pd.Series(cat.categories.astype(str))
        clean = names.map(_norm)
        rep[f"{col}_extra_spaces"] = int((names.str.replace(r"\s+", " ", regex=True).str.strip() != names)
                                         .to_numpy()[cat.codes].sum())
        df[col + "_blank"] = clean.eq("").to_numpy()[cat.codes]
        df[col + "_key"] = pd.factorize(clean.str.casefold())[0][cat.codes]
    blank = df["album_name_blank"] | df["artist_name_blank"]
    rep["blank_after_normalisation"] = int(blank.sum())
    df = df[~blank & (df["playcount"] > 0)]
    dup = df.duplicated(["user_id", "album_name_key", "artist_name_key"])
    rep["duplicates_merged"] = int(dup.sum())
    rep["rows_clean"] = int(len(df) - dup.sum())
    rep["n_artists"] = int(df["artist_name_key"].nunique())
    rep["n_albums"] = int(len(df[["album_name_key", "artist_name_key"]].drop_duplicates()))
    rep["total_playcount"] = int(df["playcount"].sum())
    return {k: (v if isinstance(v, float) else int(v)) for k, v in rep.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/csv-user_top_albums.csv")
    ap.add_argument("--out", default="results/full_dataset_audit.json")
    a = ap.parse_args()
    rep = audit(a.raw)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
