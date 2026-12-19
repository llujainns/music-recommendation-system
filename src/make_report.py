"""Build reports/report.md and reports/presentation.pptx from the REAL files in results/ and visualizations/.

Run after run_pipeline.py (or after the notebooks):   python -m src.make_report
No number in the report is typed by hand; everything is read from results/.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, V = ROOT / "results", ROOT / "visualizations"


def _load():
    j = lambda n: json.loads((R / n).read_text())
    return dict(clean=j("cleaning_report.json"), eda=j("eda_summary.json"), split=j("split_info.json"),
                ev=pd.read_csv(R / "evaluation_results.csv"), art=pd.read_csv(R / "top_artists.csv"),
                alb=pd.read_csv(R / "top_albums.csv"), ex=pd.read_csv(R / "example_recommendations.csv"))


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
    for u in ex["user_id"].unique():
        for m, title in [("cf", "Item-based CF"), ("popularity", "Popularity baseline")]:
            t = ex[(ex.user_id == u) & (ex.method == m)][["album_name", "artist_name", "score"]].head(10)
            ex_md += f"\n**User {u} – {title}**\n\n" + md_table(t, "{:.3f}") + "\n"
    comparison = (
        f"Item-based CF {'outperformed' if cf_wins else 'did not outperform'} the popularity baseline on "
        + ("all three metrics" if cf_wins else "every metric")
        + f": NDCG@10 {v['NDCG@10'][0]:.4f} → {v['NDCG@10'][1]:.4f} ({v['NDCG@10'][2]:+.1f}%), "
        f"Recall@10 {v['Recall@10'][0]:.4f} → {v['Recall@10'][1]:.4f} ({v['Recall@10'][2]:+.1f}%), "
        f"Precision@10 {v['Precision@10'][0]:.4f} → {v['Precision@10'][1]:.4f} ({v['Precision@10'][2]:+.1f}%).")
    return f"""# Music Recommendation System Using Data Mining – Final Report

*All numbers in this report are computed from the dataset by the code in this repository
(`results/*.json|csv`) and inserted automatically by `src/make_report.py`.*

## 1. Introduction
The goal is to analyse users' listening behaviour and recommend **albums and artists**. The data is the
Last.fm-based *music-listening-profiles-500k* dataset (Hugging Face, `GabeKahen/music-listening-profiles-500k`, MIT licence).
We use its `csv-user_top_albums.csv` table, so the system is **album-level**: it does not recommend individual tracks.

## 2. Data and preprocessing
Columns: `user_id`, `rank`, `album_name`, `artist_name`, `playcount`, `mbid`. Each user contributes a *top-N* list, not their full library.
The raw file is large, so a reproducible sample of **{c.get('user_fraction_sampled', 1.0):.1%} of users** was processed (users are sampled whole).

| Step | Rows affected |
|---|---|
| Raw rows loaded | {c['rows_raw']:,} |
| Dropped: missing user / album / artist / playcount | {c['dropped_missing_essential']:,} |
| Dropped: playcount ≤ 0 | {c['dropped_nonpositive_playcount']:,} |
| Duplicate user-album rows aggregated (playcount summed, best rank kept) | {c['duplicate_user_album_rows']:,} |
| **Clean user-album interactions** | **{c['rows_clean']:,}** |

Other steps: numeric type conversion; Unicode/whitespace normalisation of names; a case-insensitive `album_id = artist || album`;
feature `log_playcount = log1p(playcount)`.

## 3. Exploratory analysis
* Users: **{e['n_users']:,}**, artists: **{e['n_artists']:,}**, albums: **{e['n_albums']:,}**, interactions: **{e['n_interactions']:,}**.
* Albums per user: mean {e['albums_per_user_mean']:.1f}, median {e['albums_per_user_median']:.0f}, range {e['albums_per_user_min']}–{e['albums_per_user_max']}.
* Playcount: median {e['playcount_median']:.0f}, mean {e['playcount_mean']:.1f}, 99th percentile {e['playcount_p99']:.0f}, max {e['playcount_max']:,}  (strongly right-skewed → `log1p`).
* User-album matrix density: {e['matrix_density']:.4%}.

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
1. **User-item matrix** (sparse CSR): rows users, columns albums, values `log1p(playcount)`.
2. **Popularity baseline:** albums ranked by total training playcount (same list for everyone, minus albums the user already has).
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
NDCG@10 additionally rewards ranking hits higher. Absolute values are small by construction: each user only has a short top-N list, so the held-out set is small and
many reasonable recommendations are unobserved rather than wrong.

## 6. Example recommendations
Three users (most active, median activity, least active). Full tables: `results/example_recommendations.csv`.
{ex_md}

## 7. Discussion
**What worked well.** The pipeline is fully reproducible and leakage-free (user-level split, models fit on train only). Sparse matrices and top-k pruned
similarity keep memory bounded. {comparison}

**What did not work well / caveats.** Popularity is a strong baseline when listening is concentrated on few albums (see the concentration chart), so gains from personalisation are
bounded. Cold-start users get popularity only; albums with very few listeners cannot be recommended by CF.

**Dataset limitations.** Top-N lists only (truncated, not full histories); album-level only; names are matched by text (case-insensitive) so spelling variants of the
same album remain separate items; the 500k users are Last.fm users, not a representative population; a user-level sample was used if the sample fraction is below 100%.

**Recommendation-system limitations.** Implicit feedback only (a high playcount is not necessarily a "like"); no content, time, genre or tag information; offline metrics against held-out
listening can understate true quality and do not measure novelty, diversity or user satisfaction.

**Future improvements.** Use `mbid` to merge album variants; add matrix factorisation (ALS/BPR); blend CF with popularity and artist-level signals; use tag/genre content features for cold start;
tune `k` and shrinkage on a validation split; evaluate diversity and novelty; add track-level data if available.

## 8. Reproducibility
See `README.md`. Run `python run_pipeline.py` (or the four notebooks in order), then `python -m src.make_report`.
"""


def build_pptx(d, path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    c, e, s, ev = d["clean"], d["eda"], d["split"], d["ev"]
    v = verdict(ev)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
    blank = prs.slide_layouts[6]
    INK, BLUE = RGBColor(0x19, 0x19, 0x19), RGBColor(0x25, 0x7D, 0xE0)

    def slide(title):
        sl = prs.slides.add_slide(blank)
        tb = sl.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.9)).text_frame
        tb.text = title; tb.paragraphs[0].font.size = Pt(30); tb.paragraphs[0].font.bold = True
        tb.paragraphs[0].font.color.rgb = INK
        return sl

    def bullets(sl, items, left=0.6, top=1.5, width=12, size=20):
        tf = sl.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.5)).text_frame
        tf.word_wrap = True
        for i, t in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "• " + t; p.font.size = Pt(size); p.space_after = Pt(10); p.font.color.rgb = INK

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

    sl = slide("Cleaning results")
    bullets(sl, [f"Raw rows: {c['rows_raw']:,}",
                 f"Dropped for missing essentials: {c['dropped_missing_essential']:,}",
                 f"Dropped for playcount ≤ 0: {c['dropped_nonpositive_playcount']:,}",
                 f"Duplicate user-album rows aggregated: {c['duplicate_user_album_rows']:,}",
                 f"Clean interactions: {c['rows_clean']:,}"])

    sl = slide("Dataset at a glance")
    bullets(sl, [f"{e['n_users']:,} users", f"{e['n_artists']:,} artists", f"{e['n_albums']:,} albums",
                 f"{e['n_interactions']:,} interactions", f"Matrix density {e['matrix_density']:.4%}",
                 f"Median albums per user: {e['albums_per_user_median']:.0f}"], width=5, size=22)
    pic(sl, "playcount_distribution.png", 6.2, 1.6, 6.8)

    sl = slide("Most listened-to artists and albums")
    pic(sl, "top_artists.png", 0.3, 1.5, 6.3); pic(sl, "top_albums.png", 6.8, 1.5, 6.3)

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

    ex = d["ex"]; u = ex["user_id"].iloc[0]
    sl = slide(f"Example: recommendations for user {u}")
    for i, (m, t) in enumerate([("cf", "Item-based CF"), ("popularity", "Popularity")]):
        rows = ex[(ex.user_id == u) & (ex.method == m)].head(6)
        bullets(sl, [t] + [f"{a} – {b}" for a, b in zip(rows.album_name, rows.artist_name)],
                left=0.5 + i * 6.4, top=1.5, width=6.2, size=14)

    sl = slide("Limitations and future work")
    bullets(sl, ["Top-N lists only; album-level; implicit feedback; text-matched album names",
                 "Offline metrics are low in absolute terms because held-out sets are small",
                 "Future: mbid-based deduplication, matrix factorisation (ALS/BPR), hybrid with popularity/tags,",
                 "validation-based tuning, diversity/novelty metrics, track-level data"], size=19)
    prs.save(path)


if __name__ == "__main__":
    d = _load()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/report.md").write_text(build_report(d))
    build_pptx(d, ROOT / "reports/presentation.pptx")
    print("wrote reports/report.md and reports/presentation.pptx")
