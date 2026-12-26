# Music Recommendation System Using Data Mining – Final Report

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
| Input | public CSV, as downloaded | `albums_clean.parquet`, already partly cleaned | 5% of users from the public CSV |
| Produced by | `src/audit_full.py` | Ibrahim Al-Omoush's cleaning notebook | `sample_preparation.ipynb` / `run_pipeline.py` |
| Users | 476,451 | 476,451 | 23,799 |
| Input rows | 23,822,550 | 23,822,363 | 1,189,950 |
| Exact duplicate rows | 163 | 0 | – |
| Missing user / album / artist | 0 | 0 | 0 |
| Names blank after normalisation (dropped) | 17 | – | 1 |
| Playcount ≤ 0 | 0 | 0 | 0 |
| Album / artist names with extra spaces | 11,493 / 1,759 | 11,430 / 1,735 | – |
| `mbid` missing (kept, not used by the model) | 5,732,221 (24.1%) | 5,732,142 (24.1%) | 286,888 (24.1%) |
| Duplicate user-album rows merged | 2,036 | 218 | 104 |
| **Clean rows** | **23,820,497** | **23,822,145** | **1,189,845** |
| Artists / albums after cleaning | 480,534 / 1,827,283 | 482,005 / 1,831,743 | 89,425 / 262,123 |

**Why the first two columns differ.** The notebook's input has 187 fewer rows than the public CSV because it had already been partly cleaned:
the CSV's 163 exact duplicate rows are no longer in it. The remaining 24 rows are not explained by the files we have.
The code in `src/` merges more duplicates because it also applies Unicode normalisation (NFKC), so visually equivalent spellings count as one name.

**Cleaning steps for the sample:** numeric type conversion; Unicode and whitespace normalisation of names; merging of duplicate user-album rows (playcount summed, best rank kept);
case-insensitive album identity (artist + album); feature `log_playcount = log1p(playcount)`. Names such as "NA" and "None" are real albums and are kept.

**Modelling sample.** Users are sampled whole, never row by row, so every selected profile stays complete. The sample's mean playcount (452.4) is close to the
full dataset's (453.5). **All results from Section 3 onwards describe the sample, not the full dataset.**

## 3. Exploratory analysis
* Users: **23,799**, artists: **89,425**, albums: **262,123**, interactions: **1,189,845**.
* Albums per user: mean 50.0, median 50, range 41–50.
* Playcount: median 264, mean 452.4, 99th percentile 3166, max 85,199  (strongly right-skewed → `log1p`).
* User-album matrix density: 0.0191%.

**Plays per listener (top-10 artists)**

| artist | listeners | mean plays | median plays | albums per listener | plays per album |
|---|---|---|---|---|---|
| Taylor Swift | 2,853 | 4,030 | 1,133 | 5.1 | 790 |
| Bladee | 1,020 | 2,992 | 945 | 4.1 | 733 |
| Ariana Grande | 2,180 | 2,000 | 668 | 2.7 | 743 |
| Lady Gaga | 2,675 | 1,841 | 527 | 2.5 | 747 |
| Lana Del Rey | 3,595 | 1,693 | 605 | 2.8 | 613 |
| Beyoncé | 2,181 | 1,457 | 530 | 2.1 | 703 |
| Kanye West | 2,695 | 1,292 | 482 | 2.6 | 488 |
| Charli xcx | 2,655 | 1,108 | 484 | 2.0 | 542 |
| Radiohead | 4,271 | 1,056 | 463 | 2.5 | 425 |
| Arctic Monkeys | 3,070 | 1,041 | 389 | 2.1 | 488 |

*Mean plays* is an artist's total plays divided by the number of sampled users with at least one of the artist's albums in their top-50. It adds up plays over **all** of the artist's
albums, so it is not the number of plays of one album or song. **Taylor Swift** has the highest mean (4,030), but this does not simply mean that the typical fan listens that much:

* the median is 1,133, so a few very heavy listeners pull the mean up;
* her listeners have 5.1 of her albums in their list on average, against 2.5 for Radiohead;
* per album in the list, the figure is 790, much closer to Lady Gaga (747) or Ariana Grande (743).

**Radiohead** reaches the most listeners (4,271).

**Top 10 artists**

| artist_name | total_playcount | n_listeners |
|---|---|---|
| Taylor Swift | 11,498,500 | 2,853 |
| Lana Del Rey | 6,086,462 | 3,595 |
| Lady Gaga | 4,924,889 | 2,675 |
| Radiohead | 4,508,499 | 4,271 |
| Ariana Grande | 4,360,597 | 2,180 |
| Kanye West | 3,483,078 | 2,695 |
| Arctic Monkeys | 3,195,527 | 3,070 |
| Beyoncé | 3,177,832 | 2,181 |
| Bladee | 3,051,543 | 1,020 |
| Charli xcx | 2,941,317 | 2,655 |

**Top 10 albums**

| album_name | artist_name | total_playcount | n_listeners |
|---|---|---|---|
| Blonde | Frank Ocean | 1,612,688 | 2,106 |
| Lover | Taylor Swift | 1,188,591 | 1,328 |
| In Rainbows | Radiohead | 1,178,460 | 2,486 |
| reputation | Taylor Swift | 1,167,834 | 1,309 |
| RENAISSANCE | Beyoncé | 1,108,782 | 1,250 |
| Whole Lotta Red | Playboi Carti | 1,021,281 | 1,066 |
| Norman Fucking Rockwell! | Lana Del Rey | 1,016,185 | 1,513 |
| OK Computer | Radiohead | 994,304 | 2,232 |
| folklore | Taylor Swift | 976,969 | 1,195 |
| THE TORTURED POETS DEPARTMENT: THE ANTHOLOGY | Taylor Swift | 934,402 | 749 |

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
(train rows 951,857, test rows 237,988, 23,799 users with test items; 5,000 users scored).

| model | Precision@10 | Recall@10 | NDCG@10 | n_users_evaluated |
|---|---|---|---|---|
| Popularity | 0.0158 | 0.0158 | 0.0168 | 5,000 |
| Item-based CF | 0.1196 | 0.1196 | 0.1499 | 5,000 |

![Model comparison](../visualizations/model_comparison.png)

Item-based CF outperformed the popularity baseline on all three metrics: NDCG@10 0.0168 → 0.1499 (+793.8%), Recall@10 0.0158 → 0.1196 (+655.8%), Precision@10 0.0158 → 0.1196 (+655.8%).

How to read this: Precision@10 is the share of the 10 recommended albums found in the user's held-out albums; Recall@10 the share of held-out albums recovered;
NDCG@10 additionally rewards ranking hits higher. Precision and recall are (almost) equal because nearly every user has 10 held-out albums (20% of 50), the same as the number of recommendations.
On average about 1.2 of the 10 CF recommendations are in the held-out albums, against about 0.16 for popularity. Absolute values are limited because each user only has
a short top-50 list: many reasonable recommendations are unobserved rather than wrong.

**Sensitivity to k (2,000 users).** NDCG@10 is 0.1620 for k = 10, 0.1545 for k = 50, 0.1571 for k = 100. The conclusion does not depend on k. We keep k = 50, which was fixed in advance:
choosing the best k on the test split would make the result look better than it is.

## 6. Example recommendations
Five users spread over total listening volume. Here the models are fit on the full sample, not only the training split, so popularity scores equal the totals in Section 3.
CF scores are relative ranking values and cannot be compared between users. Full tables: `results/example_recommendations.csv`.

### User 454923 (90th percentile)

**Most played:** THINK LATER – Tate McRae (8,144); Lover – Taylor Swift (3,039); reputation – Taylor Swift (2,448); Confetti (Expanded Edition) – Little Mix (2,385); 1989 (Taylor's Version) – Taylor Swift (2,175)

**Item-based CF**

| album_name | artist_name | score |
|---|---|---|
| Midnights (3am Edition) | Taylor Swift | 50.518 |
| evermore | Taylor Swift | 50.264 |
| evermore (deluxe version) | Taylor Swift | 47.375 |
| folklore (deluxe version) | Taylor Swift | 44.019 |
| 1989 (Deluxe) | Taylor Swift | 39.071 |
| emails i can't send | Sabrina Carpenter | 36.151 |
| The Life of a Showgirl | Taylor Swift | 35.088 |
| emails i can’t send fwd: | Sabrina Carpenter | 33.735 |
| 1989 (Taylor's Version) [Deluxe] | Taylor Swift | 33.492 |
| The Rise and Fall of a Midwest Princess | Chappell Roan | 31.621 |

**Popularity baseline**

| album_name | artist_name | score |
|---|---|---|
| Blonde | Frank Ocean | 1,612,688 |
| In Rainbows | Radiohead | 1,178,460 |
| RENAISSANCE | Beyoncé | 1,108,782 |
| Whole Lotta Red | Playboi Carti | 1,021,281 |
| Norman Fucking Rockwell! | Lana Del Rey | 1,016,185 |
| OK Computer | Radiohead | 994,304 |
| BRAT | Charli xcx | 927,921 |
| AM | Arctic Monkeys | 839,361 |
| Chromatica | Lady Gaga | 832,958 |
| Melodrama | Lorde | 821,934 |

### User 323978 (75th percentile)

**Most played:** You're Nothing – Iceage (2,157); Black Metal – Dean Blunt (1,239); Barter 6 – Young Thug (1,209); EVOL – Sonic Youth (1,093); Live, April Fools Day | Tempe, AZ – Iceage (967)

**Item-based CF**

| album_name | artist_name | score |
|---|---|---|
| Perfect View | Lust for Youth | 18.748 |
| A Great Chaos | Ken Carson | 17.432 |
| The World | Croatian Amor | 16.036 |
| 2 Alivë | Yeat | 15.910 |
| UTOPIA | Travis Scott | 14.923 |
| X | Ken Carson | 14.570 |
| Eternal Atake (Deluxe) - LUV vs. The World 2 | Lil Uzi Vert | 13.979 |
| No Stylist | Destroy Lonely | 13.899 |
| 2 Alivë (Geëk Pack) | Yeat | 13.071 |
| The Fool | Bladee | 12.700 |

**Popularity baseline**

| album_name | artist_name | score |
|---|---|---|
| Blonde | Frank Ocean | 1,612,688 |
| Lover | Taylor Swift | 1,188,591 |
| In Rainbows | Radiohead | 1,178,460 |
| reputation | Taylor Swift | 1,167,834 |
| RENAISSANCE | Beyoncé | 1,108,782 |
| Norman Fucking Rockwell! | Lana Del Rey | 1,016,185 |
| OK Computer | Radiohead | 994,304 |
| folklore | Taylor Swift | 976,969 |
| THE TORTURED POETS DEPARTMENT: THE ANTHOLOGY | Taylor Swift | 934,402 |
| BRAT | Charli xcx | 927,921 |

### User 41868 (median listener)

**Most played:** thank u, next – Ariana Grande (682); Sweetener – Ariana Grande (631); From the Choir Girl Hotel – Tori Amos (626); SOS – SZA (485); eternal sunshine – Ariana Grande (459)

**Item-based CF**

| album_name | artist_name | score |
|---|---|---|
| Lover | Taylor Swift | 27.551 |
| folklore | Taylor Swift | 24.653 |
| Short n' Sweet | Sabrina Carpenter | 24.134 |
| SOUR | Olivia Rodrigo | 23.991 |
| reputation | Taylor Swift | 23.294 |
| Brat and it’s completely different but also still brat | Charli xcx | 20.790 |
| Midnights (3am Edition) | Taylor Swift | 20.657 |
| Happier Than Ever | Billie Eilish | 20.553 |
| RENAISSANCE | Beyoncé | 20.411 |
| 1989 (Taylor's Version) | Taylor Swift | 20.296 |

**Popularity baseline**

| album_name | artist_name | score |
|---|---|---|
| Blonde | Frank Ocean | 1,612,688 |
| Lover | Taylor Swift | 1,188,591 |
| In Rainbows | Radiohead | 1,178,460 |
| reputation | Taylor Swift | 1,167,834 |
| RENAISSANCE | Beyoncé | 1,108,782 |
| Whole Lotta Red | Playboi Carti | 1,021,281 |
| OK Computer | Radiohead | 994,304 |
| folklore | Taylor Swift | 976,969 |
| AM | Arctic Monkeys | 839,361 |
| Chromatica | Lady Gaga | 832,958 |

### User 313473 (25th percentile)

**Most played:** Crystal Castles – Crystal Castles (423); (III) – Crystal Castles (295); Crystal Castles (II) – Crystal Castles (268); In Rainbows – Radiohead (238); Amnesty (I) – Crystal Castles (218)

**Item-based CF**

| album_name | artist_name | score |
|---|---|---|
| Loveless | my bloody valentine | 16.230 |
| Amnesiac | Radiohead | 15.856 |
| Stratosphere | Duster | 12.057 |
| Twin Fantasy | Car Seat Headrest | 11.196 |
| The Money Store | Death Grips | 9.668 |
| Turn on the Bright Lights | Interpol | 9.346 |
| Pablo Honey | Radiohead | 9.285 |
| Pink Moon | Nick Drake | 9.282 |
| Elliott Smith | Elliott Smith | 9.259 |
| XO | Elliott Smith | 8.898 |

**Popularity baseline**

| album_name | artist_name | score |
|---|---|---|
| Blonde | Frank Ocean | 1,612,688 |
| Lover | Taylor Swift | 1,188,591 |
| reputation | Taylor Swift | 1,167,834 |
| RENAISSANCE | Beyoncé | 1,108,782 |
| Whole Lotta Red | Playboi Carti | 1,021,281 |
| Norman Fucking Rockwell! | Lana Del Rey | 1,016,185 |
| folklore | Taylor Swift | 976,969 |
| THE TORTURED POETS DEPARTMENT: THE ANTHOLOGY | Taylor Swift | 934,402 |
| BRAT | Charli xcx | 927,921 |
| SOS | SZA | 874,217 |

### User 27478 (10th percentile)

**Most played:** The Black Parade – My Chemical Romance (339); Three Cheers for Sweet Revenge – My Chemical Romance (279); Silver Side Up – Nickelback (92); The Long Road – Nickelback (90); 21st Century Breakdown – Green Day (87)

**Item-based CF**

| album_name | artist_name | score |
|---|---|---|
| Toxicity | System of a Down | 7.116 |
| Hesitant Alien | Gerard Way | 5.850 |
| Life on the Murder Scene | My Chemical Romance | 5.811 |
| Nimrod | Green Day | 5.495 |
| Nightmare | Avenged Sevenfold | 5.259 |
| A Fever You Can't Sweat Out | Panic! at the Disco | 5.218 |
| Appetite for Destruction | Guns N' Roses | 5.214 |
| From Under the Cork Tree | Fall Out Boy | 4.979 |
| The Black Parade / Living With Ghosts (The 10th Anniversary Edition) | My Chemical Romance | 4.876 |
| Dark Horse | Nickelback | 4.731 |

**Popularity baseline**

| album_name | artist_name | score |
|---|---|---|
| Blonde | Frank Ocean | 1,612,688 |
| Lover | Taylor Swift | 1,188,591 |
| In Rainbows | Radiohead | 1,178,460 |
| reputation | Taylor Swift | 1,167,834 |
| RENAISSANCE | Beyoncé | 1,108,782 |
| Whole Lotta Red | Playboi Carti | 1,021,281 |
| Norman Fucking Rockwell! | Lana Del Rey | 1,016,185 |
| OK Computer | Radiohead | 994,304 |
| folklore | Taylor Swift | 976,969 |
| THE TORTURED POETS DEPARTMENT: THE ANTHOLOGY | Taylor Swift | 934,402 |


## 7. Discussion
**What worked well.** The pipeline is fully reproducible and leakage-free (user-level split, models fit on train only). Sparse matrices and top-k pruned
similarity keep memory bounded. Item-based CF outperformed the popularity baseline on all three metrics: NDCG@10 0.0168 → 0.1499 (+793.8%), Recall@10 0.0158 → 0.1196 (+655.8%), Precision@10 0.0158 → 0.1196 (+655.8%).

**What did not work well / caveats.** The popularity baseline was weak (Precision@10 0.0158): it gives almost the same list to everyone, while listening is spread over 262,123 albums.
Even with CF, most recommendations are not in the held-out albums. Cold-start users get popularity only; albums with fewer than 2 listeners cannot be recommended.
Some accounts look automated (many albums with an almost identical, very high playcount); they were not removed and inflate total playcounts.

**Dataset limitations.** Top-N lists only (truncated, not full histories); album-level only; names are matched by text (case-insensitive) so spelling variants of the
same album remain separate items; the 476,451 users are Last.fm users, not a representative population; results come from a 5% sample of users.

**Recommendation-system limitations.** Implicit feedback only (a high playcount is not necessarily a "like"); no content, time, genre or tag information; offline metrics against held-out
listening can understate true quality and do not measure novelty, diversity or user satisfaction.

**Future improvements.** Use `mbid` to merge album variants; add matrix factorisation (ALS/BPR); blend CF with popularity and artist-level signals; use tag/genre content features for cold start;
tune `k` and shrinkage on a validation split; evaluate diversity and novelty; add track-level data if available.

## 8. Reproducibility
See `README.md`. Run `python run_pipeline.py --raw data/csv-user_top_albums.csv` (or the notebooks in order), then `python -m src.make_report`.
