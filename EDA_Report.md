# Task 5 – Milestone 1: Exploratory Data Analysis Report (`EDA_Report.md`)

**Project:** Netflix Trend Forecasting Model  
**Scope:** Milestone 1 – Historical Data Inspection & Quality Audit (Read-Only Analysis; No Model Training)  
**Original Dataset:** `dataset/Dataset.csv` (external read-only source, excluded from Git)  
**Dataset SHA-256:** `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3` (verified unchanged)

---

## 1. Dataset Dimensions and Schema

| Attribute | Observed Value |
| :--- | :--- |
| Row Count | `8,790` titles |
| Column Count | `10` columns |
| Columns & Types | `show_id` (`str`), `type` (`str`), `title` (`str`), `director` (`str`), `country` (`str`), `date_added` (`str`), `release_year` (`int64`), `rating` (`str`), `duration` (`str`), `listed_in` (`str`) |
| Content Mix | `Movie`: **6,126** (`69.69%`), `TV Show`: **2,664** (`30.31%`) |
| `release_year` Span | **1925–2021** (no observations after 2021) |
| `date_added` Span | **2008-01-01 to 2021-09-25** (0 unparsed dates) |

---

## 2. Release-Year Distribution & Annual Title Trends

- **Summary Statistics (`release_year`):**
  - Range: `1925` to `2021` (`97` calendar years spanned; `74` distinct years with ≥1 title).
  - Quartiles & Center: Q25 = `2013`, Median = `2017`, Mean = `2014.18`, Q75 = `2019`.
  - Concentration: **8,265 titles (`94.03%`)** were released in `2000–2021`, and **7,458 titles (`84.85%`)** in `2010–2021`.
- **Decade Breakdown:**
  - `1920s`: 1 | `1940s`: 15 | `1950s`: 11 | `1960s`: 25 | `1970s`: 70 | `1980s`: 129 | `1990s`: 274 | `2000s`: 807 | `2010s`: 5,913 | `2020s` (2020–2021): 1,545.
- **Peak & Recent Inflection (2010–2021):**
  - Rapid expansion from `192` titles in `2010` to an all-time catalog peak of **1,146 titles in 2018**.
  - Subsequent contraction: `1,030` (`2019`), `953` (`2020`), and `592` (`2021`).
  - **Domain Interpretation:** The post-2018 dip reflects two structural factors rather than a simple long-term collapse: (a) **acquisition lag & right-censoring** (titles released in 2019–2021 have had less time to enter the catalog before the September 25, 2021 snapshot), and (b) **2020–2021 COVID-19 production disruptions** plus partial-year coverage in 2021.

Visualizations:
- [`outputs/annual_release_trend.png`](outputs/annual_release_trend.png)
- [`outputs/release_year_distribution.png`](outputs/release_year_distribution.png)

---

## 3. Movie vs. TV Show Release Trends

| Release Year | Total Titles | Movies | TV Shows | Movie Share | TV Show Share |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2015 | 555 | 396 | 159 | 71.35% | 28.65% |
| 2016 | 901 | 658 | 243 | 73.03% | 26.97% |
| 2017 | 1,030 | 765 | 265 | 74.27% | 25.73% |
| 2018 | **1,146** | **767** | 379 | 66.93% | 33.07% |
| 2019 | 1,030 | 633 | 397 | 61.46% | 38.54% |
| 2020 | 953 | 517 | **436** | 54.25% | 45.75% |
| 2021 | 592 | 277 | 315 | 46.79% | **53.21%** |

- **Divergent Trajectories:** Movies peaked in **2018** (`767`) and fell steadily through 2021 (`277`). By contrast, TV Shows kept expanding through **2020** (`436`, its peak) and surpassed Movies in **2021** (`315` vs. `277`, `53.21%` share).
- **Zero-Year Differences:** Between `1958` and `2021` (`64` consecutive years), Movies have `0` zero-count years whereas TV Shows have `21` zero-count years (mostly pre-1990).

Visualization: [`outputs/movie_vs_tv_release_trends.png`](outputs/movie_vs_tv_release_trends.png)

---

## 4. Genre-Wise, Rating-Wise, and Country-Wise Release Trends

### 4.1 Genres (`listed_in`)
- Splitting comma-separated `listed_in` tags yields **42 unique genre categories** (multi-label, so a title can contribute to multiple genres).
- Top categories overall: `International Movies` (`2,752`), `Dramas` (`2,426`), `Comedies` (`1,674`), `International TV Shows` (`1,349`), `Documentaries` (`869`), `Action & Adventure` (`859`), `TV Dramas` (`762`), `Independent Movies` (`756`).
- In `2021` releases, `International TV Shows` (`149`) edged ahead of `International Movies` (`141`), reflecting the shift toward international episodic series.
- Visualization: [`outputs/genre_release_trends.png`](outputs/genre_release_trends.png)

### 4.2 Ratings (`rating`)
- **14 unique ratings** with zero missing values.
- Catalog volume is concentrated in mature/teen classifications: `TV-MA` (`3,205`, `36.46%`), `TV-14` (`2,157`, `24.54%`), `TV-PG` (`861`), `R` (`799`), and `PG-13` (`490`).
- `TV-MA` grew rapidly after 2014 and remained the largest category in `2021` (`270` releases vs. `151` `TV-14`).
- Visualization: [`outputs/rating_release_trends.png`](outputs/rating_release_trends.png)

### 4.3 Countries (`country`)
- `86` raw single/primary strings; after splitting comma-separated credits and excluding `"Not Given"` (`287` rows), there are **85 unique country tokens**.
- Top production countries (split credits): `United States` (`3,240`), `India` (`1,057`), `United Kingdom` (`638`), `Pakistan` (`421`), `Canada` (`271`), `Japan` (`259`), `South Korea` (`214`), `France` (`213`), `Spain` (`182`), `Mexico` (`138`).
- International growth accelerated sharply from 2014 onward; in `2021`, `United States` (`168`) and `Pakistan` (`93`) led observed credits in the snapshot.
- Visualization: [`outputs/country_release_trends.png`](outputs/country_release_trends.png)

---

## 5. Missing Values, Missing Calendar Years, and Data-Quality Issues

### 5.1 Missing Values & Sentinel Tokens
- **True `NaN` count:** `0` across all 10 columns.
- **Sentinel `"Not Given"` placeholders:**
  - `director`: **2,588 rows (`29.44%`)** carry `"Not Given"`.
  - `country`: **287 rows (`3.27%`)** carry `"Not Given"`.
- **Non-breaking space (`\xa0`) artifacts:** `5` titles contain `\xa0` (including `"Consequences\xa0"`).
- **Literal `"Unknown"` title:** `show_id = s1468` (`Movie`, `2011`, `United Kingdom`) has title `"Unknown"` — this is an actual film title, not a missing placeholder.

### 5.2 Missing Calendar Years (`release_year`)
- Across `1925–2021` (`97` calendar years), **23 calendar years have zero titles** (`1926–1941`, `1948–1953`, `1957`).
- From **1958 to 2021** (`64` consecutive years), there are **0 missing years**.

### 5.3 Duplicate and Repeated-Title Records
- **Exact full-row duplicates:** `0`
- **Duplicate `show_id`:** `0`
- **Exact `title` duplicates:** `3` pairs (`6` rows) with identical metadata except `show_id`:
  - `15-Aug` (`s3963`, `s5967` — 2019 Movie, India)
  - `22-Jul` (`s4523`, `s5966` — 2018 Movie, Norway)
  - `9-Feb` (`s3997`, `s5965` — 2018 TV Show, Pakistan)
- **Normalized `title` duplicates (strip `\xa0` + case-insensitive):** `9` pairs (`18` rows), comprising:
  - `1` additional exact-metadata duplicate masked by trailing `\xa0`: `Consequences` (`s3372`, `s6530` — 2014 Movie, Turkey).
  - `3` re-added / case-variant same-work entries with different `date_added` (and for *Esperando la carroza*, differing ratings `TV-MA` vs `NR`): *Esperando la carroza* (1985), *Love in a Puff* (2010), *Sin senos sí hay paraíso* (2018).
  - `2` genuinely distinct works sharing a title: *Death Note* (2017 US Movie vs. 2006 Japanese Anime TV Show) and *Fullmetal Alchemist* (2017 Movie vs. 2003 Anime TV Show).
- **Impact note:** Even the 7 same-work pairs represent `<0.1%` of the 8,790-row catalog, but deduplicating by `(normalized_title, type, release_year)` is a clean optional sensitivity check in Milestone 2.

Visualization: [`outputs/missing_year_and_quality_analysis.png`](outputs/missing_year_and_quality_analysis.png)

---

## 6. `date_added` Distribution and Relationship with `release_year`

- **Coverage:** `date_added` spans **2008-01-01 to 2021-09-25** (`14` calendar years; **2021 is incomplete**, stopping ~3 months before year-end).
- **Peak Comparison:**
  - `date_added` peaked in **2019** with **2,016 additions** (followed by `1,879` in `2020` and `1,498` through Sep 25, `2021`).
  - Original `release_year` peaked in **2018** with **1,146 titles**.
- **Addition Lag (`date_added_year - release_year`):**
  - Mean: `4.69` years (SD `8.79`), Median: `1.0` year, IQR: `[0.0, 5.0]`, Max: `93` years (1925 film added in 2018).
  - `36.85%` of titles were added in the same calendar year they were released (`lag == 0`).
  - **Negative Lag Anomalies (`14` records):** `lag` of `-1` to `-3` years (12 TV Shows, 2 Movies), typically caused by `release_year` updating to a later season while `date_added` records the original Season 1 addition date (e.g., *Jack Taylor*, *Sense8*, *BoJack Horseman*, *Arrested Development*).
- **Critical Distinction:** `release_year` measures *when content was originally released*, whereas `date_added` measures *when Netflix licensed or launched it on the platform*. They must never be conflated in forecasting.

Visualization: [`outputs/date_added_trend_and_lag.png`](outputs/date_added_trend_and_lag.png)

---

## 7. Generated Artifacts

- EDA Script: [`eda.py`](eda.py)
- Shared Utilities: [`data_utils.py`](data_utils.py)
- Machine-Readable Summary: [`outputs/eda_summary.json`](outputs/eda_summary.json)
- Charts (`8` PNGs): `annual_release_trend.png`, `movie_vs_tv_release_trends.png`, `genre_release_trends.png`, `rating_release_trends.png`, `country_release_trends.png`, `release_year_distribution.png`, `date_added_trend_and_lag.png`, `missing_year_and_quality_analysis.png` under [`outputs/`](outputs).

