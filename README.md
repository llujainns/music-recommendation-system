# Music Recommendation System Using Data Mining

Album and artist recommendations from Last.fm listening profiles, using a **popularity baseline** and
**item-based collaborative filtering** (cosine similarity on a sparse user-album matrix), evaluated with
Precision@10, Recall@10 and NDCG@10.

> **Scope:** the data used is the *top albums* table, so recommendations are **album-level** (with their artists), not track-level.

## Dataset (not included in this repo)
Source: https://huggingface.co/datasets/GabeKahen/music-listening-profiles-500k (MIT licence, ~9 GB in total).
You only need **`csv-user_top_albums.csv`** (`user_id, rank, album_name, artist_name, playcount, mbid`).

```bash
pip install huggingface_hub
huggingface-cli download GabeKahen/music-listening-profiles-500k csv-user_top_albums.csv \
    --repo-type dataset --local-dir data/
```
(or download the file manually from the "Files" tab into `data/`).

## Quick start
```bash
pip install -r requirements.txt
pytest -q                                   # unit tests (no dataset needed)

# Option A - one command (clean -> EDA -> evaluate -> examples)
python run_pipeline.py --raw data/csv-user_top_albums.csv --user-fraction 0.05
python -m src.audit_full                    # full-dataset cleaning audit (needs ~11 GB RAM)
python -m src.make_report                   # writes reports/Final_Report.md + reports/presentation.pptx

# Option B - run src.audit_full once, then the notebooks in order from inside notebooks/
#   sample_preparation -> data_analysis -> recommendation_model -> evaluation
```
`data_cleaning.ipynb` is the full-dataset cleaning study: it runs on Google Colab only (it reads files from Google Drive) and is not needed for the steps above.

`--user-fraction` keeps a reproducible fraction of *users* (whole profiles). 0.05 is comfortable on a laptop; raise it
(up to 1.0) if you have the RAM. Notebook settings can also be set via env vars `MRS_RAW`, `MRS_USER_FRACTION`, `MRS_MAX_EVAL_USERS`.

## Structure
```
data/            raw CSV (git-ignored) + albums_clean.csv.gz (generated)
notebooks/       data_cleaning (Colab, full data), sample_preparation, data_analysis, recommendation_model, evaluation (.ipynb)
src/             preprocessing.py, recommendation.py, eda.py, audit_full.py, make_report.py, make_synthetic.py
tests/           pytest unit tests
visualizations/  generated PNG charts
results/         generated JSON/CSV (cleaning report, EDA stats, metrics, example recommendations)
reports/         generated Final_Report.md and presentation.pptx
run_pipeline.py  end-to-end script
```

## Method
1. **Cleaning** – numeric types, Unicode/whitespace name normalisation, drop missing/invalid (≤ 0) playcounts,
   aggregate duplicate user-album rows (sum playcount, best rank), `log_playcount = log1p(playcount)`.
2. **EDA** – unique users/artists/albums, top-10 artists/albums, playcount and activity distributions.
3. **Models** – sparse CSR matrix (`log1p(playcount)`); popularity = total playcount; item-CF = cosine similarity between albums
   (top-50 neighbours each), score(u, j) = Σ x_ui · sim(i, j), heard albums excluded.
4. **Evaluation** – per-user 80/20 split of interactions, models fit on train only, metrics@10 on held-out albums.

```python
from src.preprocessing import load_clean
from src.recommendation import MusicRecommender
rec = MusicRecommender().fit(load_clean("data/albums_clean.csv.gz"))
rec.recommend_albums(user_id=123, top_n=10)                    # item-based CF
rec.recommend_albums(user_id=123, top_n=10, method="popularity")
```

## Notes
* No statistic in the report is typed by hand; `src/make_report.py` reads everything from `results/`.
* `src/make_synthetic.py` makes a *synthetic* file with the same schema, only for smoke tests. Never report numbers from it.
