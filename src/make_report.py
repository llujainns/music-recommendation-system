"""Build reports/Final_Report.md and reports/presentation.pptx from the REAL files in results/ and visualizations/.

Run after run_pipeline.py (or after the notebooks):   python -m src.make_report
No number in the report is typed by hand; everything is read from results/.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, V = ROOT / "results", ROOT / "visualizations"


NA = dict(keep_default_na=False)      # "NA" / "None" are real album names


def _load():
    j = lambda n: json.loads((R / n).read_text())
    eda = {k: int(v) if k.startswith(("n_", "total", "playcount_max", "albums_per_user_mi", "albums_per_user_max")) else v
           for k, v in j("eda_summary.json").items()}      # notebooks write every value as a float
    return dict(full=j("full_dataset_audit.json"), nb=j("cleaning_notebook_summary.json"),
                sens=pd.read_csv(R / "sensitivity_k_neighbors.csv").set_index("k_neighbors")["NDCG@10"],
                ppl=pd.read_csv(R / "plays_per_listener.csv"), hist=pd.read_csv(R / "example_history.csv", **NA),
                clean=j("cleaning_report.json"), eda=eda, split=j("split_info.json"),
                ev=pd.read_csv(R / "evaluation_results.csv"), art=pd.read_csv(R / "top_artists.csv"),
                alb=pd.read_csv(R / "top_albums.csv"), ex=pd.read_csv(R / "example_recommendations.csv", **NA))


def verdict(ev):
    r = ev.set_index("model")
    out = {}
    for m in ["Precision@10", "Recall@10", "NDCG@10"]:
        p, c = r.loc["Popularity", m], r.loc["Item-based CF", m]
        out[m] = (p, c, (c / p - 1) * 100 if p > 0 else float("nan"))
    return out


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)
                                        for v in row) + " |")
    return "\n".join(lines)


def build_report(d) -> str:
    c, e, s, ev = d["clean"], d["eda"], d["split"], d["ev"]
    v = verdict(ev)
    cf_wins = all(x[1] > x[0] for x in v.values())
    ex = d["ex"]
    ex_md = ""
    for u, h in d["hist"].groupby("user_id", sort=False):
        ex_md += (f"\n### User {u} ({h['label'].iloc[0]})\n\n**Most played:** "
                  + "; ".join(f"{a} – {b} ({n:,})" for a, b, n in zip(h.album_name, h.artist_name, h.playcount)) + "\n")
        for m, title in [("cf", "Item-based CF"), ("popularity", "Popularity baseline")]:
            t = ex[(ex.user_id == u) & (ex.method == m)][["album_name", "artist_name", "score"]].head(10)
            ex_md += f"\n**{title}**\n\n" + md_table(t, "{:.3f}" if m == "cf" else "{:,.0f}") + "\n"
    f, nb, ppl = d["full"], d["nb"], d["ppl"].set_index("artist_name")
    ts, rh = ppl.loc["Taylor Swift"], ppl.loc["Radiohead"]
    comparison = (
        f"Item-based CF {'outperformed' if cf_wins else 'did not outperform'} the popularity baseline on "
        + ("all three metrics" if cf_wins else "every metric")
        + f": NDCG@10 {v['NDCG@10'][0]:.4f} → {v['NDCG@10'][1]:.4f} ({v['NDCG@10'][2]:+.1f}%), "
        f"Recall@10 {v['Recall@10'][0]:.4f} → {v['Recall@10'][1]:.4f} ({v['Recall@10'][2]:+.1f}%), "
        f"Precision@10 {v['Precision@10'][0]:.4f} → {v['Precision@10'][1]:.4f} ({v['Precision@10'][2]:+.1f}%).")
    ppl_md = md_table(pd.DataFrame({
        "artist": d["ppl"].artist_name, "listeners": d["ppl"].n_listeners,
        "mean plays": d["ppl"].mean_plays.map("{:,.0f}".format), "median plays": d["ppl"].median_plays.map("{:,.0f}".format),
        "albums per listener": d["ppl"].albums_per_listener.map("{:.1f}".format),
        "plays per album": d["ppl"].plays_per_album.map("{:,.0f}".format)}))
    return f"""# Music Recommendation System Using Data Mining – Final Report

*All numbers in this report are computed from the dataset by the code in this repository
(`results/*.json|csv`) and inserted automatically by `src/make_report.py`; the `data_cleaning.ipynb` column in Section 2 is copied from that notebook's saved output.*

## 1. Introduction
The goal is to analyse users' listening behaviour and recommend **albums and artists**. The data is the
Last.fm-based *music-listening-profiles-500k* dataset (Hugging Face, `GabeKahen/music-listening-profiles-500k`, MIT licence).
We use its `csv-user_top_albums.csv` table, so the system is **album-level**: it does not recommend individual tracks.

## 2. Data and preprocessing
Columns: `user_id`, `rank`, `album_name`, `artist_name`, `playcount`, `mbid`. Each user contributes a *top-50* list, not their full library.

Three cleaning outputs appear in this project. They describe different inputs and must not be mixed:

| | Full raw CSV | Full table in `data_cleaning.ipynb` | Modelling sample |
|---|---|---|---|
| Input | public CSV, as downloaded | `albums_clean.parquet`, already partly cleaned | {c['user_fraction_sampled']:.0%} of users from the public CSV |
| Produced by | `src/audit_full.py` | Ibrahim Al-Omoush's cleaning notebook | `sample_preparation.ipynb` / `run_pipeline.py` |
| Users | {f['n_users']:,} | {nb['n_users']:,} | {c['n_users']:,} |
| Input rows | {f['rows_raw']:,} | {nb['rows_input']:,} | {c['rows_raw']:,} |
| Exact duplicate rows | {f['exact_duplicates']:,} | {nb['exact_duplicates']:,} | – |
| Missing user / album / artist | {f['missing_user_album_artist']:,} | 0 | {c['missing_before']['album_name'] + c['missing_before']['artist_name']:,} |
| Names blank after normalisation (dropped) | {f['blank_after_normalisation']:,} | – | {c['dropped_missing_essential']:,} |
| Playcount ≤ 0 | {f['nonpositive_playcount']:,} | 0 | {c['dropped_nonpositive_playcount']:,} |
| Album / artist names with extra spaces | {f['album_name_extra_spaces']:,} / {f['artist_name_extra_spaces']:,} | {nb['album_name_extra_spaces']:,} / {nb['artist_name_extra_spaces']:,} | – |
| `mbid` missing (kept, not used by the model) | {f['mbid_missing']:,} ({f['mbid_missing'] / f['rows_raw']:.1%}) | {nb['mbid_missing']:,} ({nb['mbid_missing'] / nb['rows_input']:.1%}) | {c['missing_before']['mbid']:,} ({c['missing_before']['mbid'] / c['rows_raw']:.1%}) |
| Duplicate user-album rows merged | {f['duplicates_merged']:,} | {nb['duplicates_merged']:,} | {c['duplicate_user_album_rows']:,} |
| **Clean rows** | **{f['rows_clean']:,}** | **{nb['rows_clean']:,}** | **{c['rows_clean']:,}** |
| Artists / albums after cleaning | {f['n_artists']:,} / {f['n_albums']:,} | {nb['n_artists']:,} / {nb['n_albums']:,} | {c['n_artists']:,} / {c['n_albums']:,} |

**Why the first two columns differ.** The notebook's input has {f['rows_raw'] - nb['rows_input']:,} fewer rows than the public CSV because it had already been partly cleaned:
the CSV's {f['exact_duplicates']:,} exact duplicate rows are no longer in it. The remaining {f['rows_raw'] - nb['rows_input'] - f['exact_duplicates']:,} rows are not explained by the files we have.
The code in `src/` merges more duplicates because it also applies Unicode normalisation (NFKC), so visually equivalent spellings count as one name.

**Cleaning steps for the sample:** numeric type conversion; Unicode and whitespace normalisation of names; merging of duplicate user-album rows (playcount summed, best rank kept);
case-insensitive album identity (artist + album); feature `log_playcount = log1p(playcount)`. Names such as "NA" and "None" are real albums and are kept.

**Modelling sample.** Users are sampled whole, never row by row, so every selected profile stays complete. The sample's mean playcount ({e['playcount_mean']:.1f}) is close to the
full dataset's ({f['playcount_mean']:.1f}). **All results from Section 3 onwards describe the sample, not the full dataset.**

## 3. Exploratory analysis
* Users: **{e['n_users']:,}**, artists: **{e['n_artists']:,}**, albums: **{e['n_albums']:,}**, interactions: **{e['n_interactions']:,}**.
* Albums per user: mean {e['albums_per_user_mean']:.1f}, median {e['albums_per_user_median']:.0f}, range {e['albums_per_user_min']}–{e['albums_per_user_max']}.
* Playcount: median {e['playcount_median']:.0f}, mean {e['playcount_mean']:.1f}, 99th percentile {e['playcount_p99']:.0f}, max {e['playcount_max']:,}  (strongly right-skewed → `log1p`).
* User-album matrix density: {e['matrix_density']:.4%}.

**Plays per listener (top-10 artists)**

{ppl_md}

*Mean plays* is an artist's total plays divided by the number of sampled users with at least one of the artist's albums in their top-50. It adds up plays over **all** of the artist's
albums, so it is not the number of plays of one album or song. **{d['ppl'].artist_name.iloc[0]}** has the highest mean ({ts.mean_plays:,.0f}), but this does not simply mean that the typical fan listens that much:

* the median is {ts.median_plays:,.0f}, so a few very heavy listeners pull the mean up;
* her listeners have {ts.albums_per_listener:.1f} of her albums in their list on average, against {rh.albums_per_listener:.1f} for Radiohead;
* per album in the list, the figure is {ts.plays_per_album:,.0f}, much closer to Lady Gaga ({ppl.loc['Lady Gaga'].plays_per_album:,.0f}) or Ariana Grande ({ppl.loc['Ariana Grande'].plays_per_album:,.0f}).

**{d['art'].loc[d['art'].n_listeners.idxmax(), 'artist_name']}** reaches the most listeners ({d['art'].n_listeners.max():,}).

**Top 10 artists**

{md_table(d['art'][['artist_name', 'total_playcount', 'n_listeners']])}

**Top 10 albums**

{md_table(d['alb'][['album_name', 'artist_name', 'total_playcount', 'n_listeners']])}

![Top artists](../visualizations/top_artists.png)
![Top albums](../visualizations/top_albums.png)
![Playcount distribution](../visualizations/playcount_distribution.png)
![User activity](../visualizations/user_activity.png)
![Popularity concentration](../visualizations/popularity_longtail.png)

## 4. Models
The recommendation model of this project is **item-based collaborative filtering**; popularity is only the baseline it is compared with.
Both use listening data only (no text or content features).

1. **User-item matrix** (sparse CSR): rows users, columns albums, values `log1p(playcount)`.
2. **Popularity baseline:** albums ranked by total playcount in the data the model is fit on (same list for everyone, minus albums the user already has).
3. **Item-based collaborative filtering:** cosine similarity between album columns, keeping the 50 nearest neighbours per album.
   Score(u, j) = Σᵢ x_ui · sim(i, j) over the user's albums; heard albums are excluded; results ranked by score.
   Albums with < 2 listeners are excluded from the similarity model.
4. `recommend_albums(user_id, top_n=10)` returns album, artist and score; unknown users fall back to popularity.

## 5. Evaluation
Per-user split: 20% of each eligible user's albums (≥ 5 albums) held out for test, 80% for training; both models are fit on training data only
(train rows {s['train_rows']:,}, test rows {s['test_rows']:,}, {s['users_with_test']:,} users with test items; {int(ev['n_users_evaluated'].iloc[0]):,} users scored).

{md_table(ev)}

![Model comparison](../visualizations/model_comparison.png)

{comparison}

How to read this: Precision@10 is the share of the 10 recommended albums found in the user's held-out albums; Recall@10 the share of held-out albums recovered;
NDCG@10 additionally rewards ranking hits higher. Precision and recall are (almost) equal because nearly every user has 10 held-out albums (20% of 50), the same as the number of recommendations.
On average about {v['Precision@10'][1] * 10:.1f} of the 10 CF recommendations are in the held-out albums, against about {v['Precision@10'][0] * 10:.2f} for popularity. Absolute values are limited because each user only has
a short top-50 list: many reasonable recommendations are unobserved rather than wrong.

**Sensitivity to k (2,000 users).** NDCG@10 is {", ".join(f"{x:.4f} for k = {k}" for k, x in d['sens'].items())}. The conclusion does not depend on k. We keep k = 50, which was fixed in advance:
choosing the best k on the test split would make the result look better than it is.

## 6. Example recommendations
Five users spread over total listening volume. Here the models are fit on the full sample, not only the training split, so popularity scores equal the totals in Section 3.
CF scores are relative ranking values and cannot be compared between users. Full tables: `results/example_recommendations.csv`.
{ex_md}

## 7. Discussion
**What worked well.** The pipeline is fully reproducible and leakage-free (user-level split, models fit on train only). Sparse matrices and top-k pruned
similarity keep memory bounded. {comparison}

**What did not work well / caveats.** The popularity baseline was weak (Precision@10 {v['Precision@10'][0]:.4f}): it gives almost the same list to everyone, while listening is spread over {e['n_albums']:,} albums.
Even with CF, most recommendations are not in the held-out albums. Cold-start users get popularity only; albums with fewer than 2 listeners cannot be recommended.
Some accounts look automated (many albums with an almost identical, very high playcount); they were not removed and inflate total playcounts.

**Dataset limitations.** Top-N lists only (truncated, not full histories); album-level only; names are matched by text (case-insensitive) so spelling variants of the
same album remain separate items; the {f['n_users']:,} users are Last.fm users, not a representative population; results come from a {c['user_fraction_sampled']:.0%} sample of users.

**Recommendation-system limitations.** Implicit feedback only (a high playcount is not necessarily a "like"); no content, time, genre or tag information; offline metrics against held-out
listening can understate true quality and do not measure novelty, diversity or user satisfaction.

**Future improvements.** Use `mbid` to merge album variants; add matrix factorisation (ALS/BPR); blend CF with popularity and artist-level signals; use tag/genre content features for cold start;
tune `k` and shrinkage on a validation split; evaluate diversity and novelty; add track-level data if available.

## 8. Reproducibility
See `README.md`. Run `python run_pipeline.py --raw data/csv-user_top_albums.csv` (or the notebooks in order), then `python -m src.make_report`.
"""


def _short(s, n=68):
    return s if len(s) <= n else s[: n - 1] + "…"


def build_pptx(d, path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    c, e, s, ev = d["clean"], d["eda"], d["split"], d["ev"]
    v = verdict(ev)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
    blank = prs.slide_layouts[6]
    INK, BLUE = RGBColor(0x19, 0x19, 0x19), RGBColor(0x25, 0x7D, 0xE0)

    def slide(title):
        sl = prs.slides.add_slide(blank)
        tb = sl.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.9)).text_frame
        tb.word_wrap = True; tb.text = title; tb.paragraphs[0].font.size = Pt(30); tb.paragraphs[0].font.bold = True
        tb.paragraphs[0].font.color.rgb = INK
        return sl

    def bullets(sl, items, left=0.6, top=1.5, width=12, size=20):
        tf = sl.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.5)).text_frame
        tf.word_wrap = True
        for i, t in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "• " + t; p.font.size = Pt(size); p.space_after = Pt(10); p.font.color.rgb = INK

    def table(sl, rows, left, top, widths, size=16, num=True):
        t = sl.shapes.add_table(len(rows), len(widths), Inches(left), Inches(top), Inches(sum(widths)), Inches(0.55 * len(rows))).table
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j); cell.text = val; cell.fill.solid()
                cell.fill.fore_color.rgb = BLUE if i == 0 else RGBColor(0xFF, 0xFF, 0xFF) if i % 2 else RGBColor(0xF3, 0xF6, 0xFA)
                q = cell.text_frame.paragraphs[0]; q.font.size = Pt(size); q.font.bold = i == 0
                q.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
                if num and j:
                    q.alignment = PP_ALIGN.RIGHT

    def pic(sl, name, left, top, width):
        sl.shapes.add_picture(str(V / name), Inches(left), Inches(top), width=Inches(width))

    sl = prs.slides.add_slide(blank)
    tf = sl.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.5), Inches(2.5)).text_frame; tf.word_wrap = True
    tf.text = "Music Recommendation System Using Data Mining"; tf.paragraphs[0].font.size = Pt(40)
    tf.paragraphs[0].font.bold = True; tf.paragraphs[0].font.color.rgb = BLUE
    p = tf.add_paragraph(); p.text = "Album and artist recommendations from Last.fm listening behaviour"; p.font.size = Pt(22)

    sl = slide("Problem and data")
    bullets(sl, ["Goal: recommend albums/artists that match a user's listening taste",
                 "Data: Last.fm music-listening-profiles-500k (Hugging Face, MIT) – top-albums table",
                 "Columns: user_id, rank, album_name, artist_name, playcount, mbid",
                 "Scope: album-level only (no track-level recommendations)",
                 f"Processed sample: {c.get('user_fraction_sampled', 1.0):.1%} of users, {c['rows_raw']:,} raw rows"])

    sl = slide("Workflow")
    bullets(sl, ["1. Clean: types, names, missing, invalid and duplicate rows, log1p(playcount)",
                 "2. Explore: top artists/albums, playcount and activity distributions",
                 "3. Model: sparse user-album matrix → popularity baseline + item-based CF (cosine)",
                 "4. Evaluate: per-user 80/20 split, Precision/Recall/NDCG@10, no leakage",
                 "5. Present: example recommendations, discussion, limitations"])

    sl = slide("Data cleaning: full dataset vs our sample")
    f = d["full"]
    table(sl, [["", "Full raw CSV", f"{c['user_fraction_sampled']:.0%} modelling sample"],
               ["Users", f"{f['n_users']:,}", f"{c['n_users']:,}"],
               ["Raw rows", f"{f['rows_raw']:,}", f"{c['rows_raw']:,}"],
               ["Dropped (blank names)", f"{f['blank_after_normalisation']:,}", f"{c['dropped_missing_essential']:,}"],
               ["Duplicate rows merged", f"{f['duplicates_merged']:,}", f"{c['duplicate_user_album_rows']:,}"],
               ["Clean rows", f"{f['rows_clean']:,}", f"{c['rows_clean']:,}"],
               ["Mean playcount", f"{f['playcount_mean']:.1f}", f"{e['playcount_mean']:.1f}"]], 0.6, 1.5, [4.2, 3.9, 3.9])
    bullets(sl, ["Whole users are sampled, so every profile stays complete. All results that follow use the sample."], top=5.9, size=18)

    sl = slide("Dataset at a glance")
    bullets(sl, [f"{e['n_users']:,} users", f"{e['n_artists']:,} artists", f"{e['n_albums']:,} albums",
                 f"{e['n_interactions']:,} interactions", f"Matrix density {e['matrix_density']:.4%}",
                 f"Median albums per user: {e['albums_per_user_median']:.0f}"], width=5, size=22)
    pic(sl, "playcount_distribution.png", 6.2, 1.6, 6.8)

    sl = slide("Most listened-to artists and albums")
    pic(sl, "top_artists.png", 0.3, 1.5, 6.3); pic(sl, "top_albums.png", 6.8, 1.5, 6.3)

    t = d["ppl"].head(6); ts = d["ppl"].set_index("artist_name").loc["Taylor Swift"]
    sl = slide("Plays per listener: read the average with care")
    table(sl, [["Artist", "Mean plays", "Median plays", "Albums per listener", "Plays per album"]] +
          [[x.artist_name, f"{x.mean_plays:,.0f}", f"{x.median_plays:,.0f}", f"{x.albums_per_listener:.1f}", f"{x.plays_per_album:,.0f}"]
           for x in t.itertuples()], 0.6, 1.4, [3.6, 2.1, 2.1, 2.3, 2.0])
    bullets(sl, [f"Taylor Swift's {ts.mean_plays:,.0f} adds up all her albums, not one album or song",
                 f"Her median listener has {ts.median_plays:,.0f} plays: a few heavy listeners raise the mean"], top=5.4, size=18)

    sl = slide("Listening activity and popularity concentration")
    pic(sl, "user_activity.png", 0.3, 1.6, 6.3); pic(sl, "popularity_longtail.png", 6.8, 1.6, 6.3)

    sl = slide("Recommendation models")
    bullets(sl, ["Sparse CSR user × album matrix, values = log1p(playcount)",
                 "Baseline: rank albums by total playcount",
                 "Item-based CF: cosine similarity between albums, 50 nearest neighbours each",
                 "Score(u, j) = Σ x_ui · sim(i, j); already-heard albums excluded; ranked by score",
                 "recommend_albums(user_id, top_n) → album, artist, score"])

    sl = slide("Evaluation: popularity vs collaborative filtering")
    pic(sl, "model_comparison.png", 0.4, 1.5, 7.2)
    bullets(sl, [f"{m}: {x[0]:.4f} → {x[1]:.4f} ({x[2]:+.1f}%)" for m, x in v.items()] +
            [f"{int(ev['n_users_evaluated'].iloc[0]):,} users evaluated", "Train/test split per user: 80/20"],
            left=7.9, top=1.8, width=5, size=17)

    ex = d["ex"]
    for u, h in d["hist"].groupby("user_id", sort=False):
        sl = slide(f"Example: user {u} ({h['label'].iloc[0]})")
        cols = [("Most played", h)] + [(t, ex[(ex.user_id == u) & (ex.method == m)])
                                       for m, t in [("cf", "Item-based CF recommends"), ("popularity", "Popularity recommends")]]
        rows = [[t for t, _ in cols]] + [[_short(f"{q.album_name.iloc[i]} – {q.artist_name.iloc[i]}") for _, q in cols] for i in range(5)]
        table(sl, rows, 0.6, 1.5, [4.0, 4.1, 4.0], num=False)

    sl = slide("Limitations and future work")
    bullets(sl, ["Top-N lists only; album-level; implicit feedback; text-matched album names",
                 "Held-out albums are only 10 per user, so many good recommendations go uncounted",
                 "Future: mbid-based deduplication, matrix factorisation (ALS/BPR), hybrid with popularity/tags, "
                 "validation-based tuning, diversity/novelty metrics, track-level data"], size=19)
    prs.save(path)


if __name__ == "__main__":
    d = _load()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/Final_Report.md").write_text(build_report(d), encoding="utf-8")
    build_pptx(d, ROOT / "reports/presentation.pptx")
    print("wrote reports/Final_Report.md and reports/presentation.pptx")
