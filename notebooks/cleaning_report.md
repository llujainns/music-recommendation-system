# Data Cleaning Report

**Author:** Ibrahim Al-Omoush — Data Cleaning & Preprocessing
**Notebook:** `data_cleaning.ipynb`
**Output:** `cleaned_data.parquet`

## 1. Goal

Turn the raw Last.fm listening data into a clean dataset that is ready for analysis (Data Analysis & Visualization) and for the recommendation model (item-based collaborative filtering with cosine similarity, compared with a popularity baseline).

## 2. Data Sources

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `users_clean.csv` | 475,861 | 3 | `user_id`, `country`, `total_scrobbles` (one row per user) |
| `albums_clean.parquet` | 23,822,363 | 6 | `user_id`, `rank`, `album_name`, `artist_name`, `playcount`, `mbid` |

Each row of the albums file is one album in one user's top-50 list:

- `user_id`: the user (476,451 unique users). Note: 590 of these users are **not** in `users_clean.csv`, which is why the albums file has more users (476,451) than the users file (475,861). Every user in the users file appears in the albums file.
- `rank`: position of the album in the user's top list (1 = most played, up to 50)
- `album_name`, `artist_name`: album and artist names
- `playcount`: how many times the user played the album
- `mbid`: MusicBrainz ID of the album (optional)

> **Input note:** `albums_clean.parquet` had already been partly cleaned. The public raw CSV has 23,822,550 rows, including 163 exact duplicates; see `results/full_dataset_audit.json`.
> The final models use a 5% sample of users taken from the public CSV by `sample_preparation.ipynb`, not `cleaned_data.parquet`.

## 3. Summary: Before vs After

| Metric | Before | After |
|---|---:|---:|
| Rows | 23,822,363 | 23,822,145 |
| Columns | 6 | 8 (`log_playcount`, `interaction_strength` added) |
| Missing `user_id` / `album_name` / `artist_name` | 0 / 0 / 0 | 0 / 0 / 0 |
| Missing `mbid` | 5,732,142 (24.1%) | 5,731,935 (24.1%, kept) |
| Album names with extra spaces | 11,430 | 0 |
| Artist names with extra spaces | 1,735 | 0 |
| Exact duplicates (user + album + artist), raw names | 0 | 0 |
| Exact duplicates after removing extra spaces | 124 | 0 |
| All hidden duplicates (after removing spaces **and** lower-casing, includes the 124) | 218 | 0 |
| Negative or zero `playcount` | 0 | 0 |
| Total `playcount` | 10,803,190,731 | 10,803,190,731 (unchanged) |

## 4. Cleaning Steps

### 4.1 Data Understanding
The files were loaded with Pandas (`read_csv`, `read_parquet` with `dtype_backend="pyarrow"` to save memory on 24M rows) and checked with `shape`, `info()`, `describe()` and `isnull().sum()`.

### 4.2 Missing Values
- `user_id`, `album_name` and `artist_name` are required. Rows missing any of them would be dropped; **none were found**.
- `mbid` is missing in **5,732,142 rows (24.1%)** before merging duplicates, and in **5,731,935 rows** after merging duplicates. It was **kept as is** and not filled, because albums are identified by artist + album name, and the model does not use `mbid`. Dropping these rows would lose a quarter of the data for no benefit.
- `users_clean.csv` has no missing values.

### 4.3 Text Cleaning
The computer treats `"Pink Floyd"` and `"Pink  Floyd"` as two different artists, which splits counts and makes one album look like two to the recommendation model.
- Every run of spaces/tabs was replaced with one space (`str.replace(r"\s+", " ", regex=True)`), then the ends were stripped (`str.strip()`).
- Fixed: **11,430 album names** and **1,735 artist names**. After cleaning: **0** problems (checked with `assert`).
- Original capitalisation was kept so names display correctly.

### 4.4 Duplicate Removal
- Exact duplicates on the raw (`user_id`, `album_name`, `artist_name`): **0**.
- After text cleaning (4.3), **124** rows became exact duplicates, because names like `"Pink  Floyd"` and `"Pink Floyd"` are now the same.
- Comparing lower-cased names as well (e.g. `Album` vs `album`) gives **218 hidden duplicates in total** (the 124 above + 94 that differ only in capitalisation).
- Instead of deleting rows at random, they were **merged** with `groupby`:
  - `playcount` → **sum** (no listening is lost)
  - `rank` → **min** (best position)
  - other columns → first non-missing value (so a merged row can gain an `mbid`)
- Checks: removed rows = 218, and the total playcount stayed **10,803,190,731**.

### 4.5 Data Types
- `user_id`, `rank`, `playcount` are `int64`.
- `playcount` is between 1 and 99,935 (no negative values).
- `rank` is between 1 and 50.

### 4.6 Feature Preparation

| Feature | Formula | Why | Mean | Median | Min | Max |
|---|---|---|---:|---:|---:|---:|
| `playcount` | — | raw listening | 453.5 | 264 | 1 | 99,935 |
| `log_playcount` | `np.log1p(playcount)` | shrinks huge playcounts so a few albums don't dominate | 5.45 | 5.58 | 0.69 | 11.51 |
| `interaction_strength` | `playcount / sum of the user's playcount in this file` | 500 plays out of 1,000 is a stronger interaction than 500 out of 100,000 | 0.020 | 0.016 | 0.0000065 | 0.992 |

`interaction_strength` is between 0 and 1 and sums to 1 for every user (checked with `assert`). The total covers only the user's top albums in this file (up to 50), not their full listening history (`total_scrobbles`).

## 5. Final Dataset

`cleaned_data.parquet`, 23,822,145 rows, 8 columns:

`user_id`, `rank`, `album_name`, `artist_name`, `playcount`, `mbid`, `log_playcount`, `interaction_strength`

- 476,451 users, 482,005 artists, 1,831,743 unique (album, artist) pairs.
- File size: about 1,335 MB.
- Saved as **Parquet** instead of CSV: CSV would be several GB for 24M rows, while Parquet is compressed and keeps the column types.

## 6. Notes for the Team

- **Analysis:** use `playcount` for "most listened" charts and `log_playcount` for distribution plots (the raw distribution is very skewed).
- **Recommendation model:** item-based collaborative filtering on a user × album matrix with `log1p(playcount)` values. Identify an album by its lower-cased `artist_name` + `album_name`. The popularity baseline is the summed `playcount` per album, grouped by the **lower-cased** artist + album names: duplicates were merged only within each user, so `Album` and `album` can still appear as two albums across different users.
- **Evaluation:** `interaction_strength` can be used to pick each user's strongest albums as ground truth for Precision@K.
