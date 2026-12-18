# Task 5 – Milestone 1: Forecasting Strategy Report (`FORECASTING_STRATEGY_Report.md`)

**Project:** Netflix Trend Forecasting Model  
**Scope:** Milestone 1 – Target Selection, Time-Series Preparation & Candidate Model Evaluation (No Models Trained; No Future Predictions Generated)  
**Diagnostics Script:** [`forecasting_strategy.py`](forecasting_strategy.py)  
**JSON Output:** [`outputs/forecasting_strategy_summary.json`](outputs/forecasting_strategy_summary.json)

---

## 1. Forecasting Target Investigation

We evaluated four candidate forecasting targets across data availability, temporal continuity, domain clarity, and forecasting feasibility (visualized in [`outputs/target_comparison_overview.png`](outputs/target_comparison_overview.png)):

| Target Option | Span & Sample Size | Zero-Count Years | Key Findings | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **A. Annual Total Titles by `release_year`** | `1925–2021` (`97` calendar yrs; `64` continuous yrs `1958–2021`) | `23` (`1925–1957`), `0` (`1958–2021`) | Complete (`0` missing `release_year`), long history, clear growth/inflection dynamics (peak `1,146` in 2018). | **Primary Target** |
| **B. Annual Movie & TV Show Counts by `release_year`** | `1925–2021` (`64` continuous total yrs `1958–2021`) | Movies: `0` (`1958–2021`)<br>TV Shows: `21` (`1958–2021`, mostly pre-1990) | Strong long-run co-movement (`r = 0.9181`), but **sharp post-2018 divergence**: Movies drop `767 -> 277` (2018–2021) while TV Shows rise to `436` (2020) and exceed Movies in 2021 (`315` vs `277`). Sums exactly to Target A. | **Co-Primary Disaggregated Targets** |
| **C. Genre-Wise Annual Release Counts (`listed_in`)** | `42` genres (`1958–2021` / `2000–2021`) | Median zero fraction: `60.94%` (`1958–2021`), `11.36%` (`2000–2021`); `28/42` genres >50% zeros in `1958–2021` | Severe long-tail sparsity plus multi-label double-counting. Only top 5 broad genres (`International Movies`, `Dramas`, `Comedies`, `International TV Shows`, `Documentaries`) are dense enough in `2000–2021`. | **Secondary / Exploratory Only** (Top 5 genres at most) |
| **D. Catalog Additions by `date_added` Year** | `2008–2021` (`14` calendar yrs) | `0` (`2008–2021`) | Measures Netflix ingestion/licensing schedule, not content release trends; only 14 annual points and `2021` is truncated on `2021-09-25`. | **Separate Optional Analysis Only** |

### Recommended Target Architecture
1. **Primary Target:** **Target A (`total_titles` by `release_year`)** — maximizes series length (`64` continuous years `1958–2021` covering `99.74%` of the catalog, or `97` years zero-filled `1925–2021`) with zero missing values.
2. **Co-Primary Disaggregated Targets:** **Target B (`movie_count` and `tv_show_count` by `release_year`)** — preserves exact additive coherence (`movie_count + tv_show_count == total_titles`) while isolating the structural shift toward TV Shows since 2018.
3. **Strict Separation of `release_year` vs. `date_added`:** Target D is never mixed with `release_year` counts because `date_added` reflects platform acquisition timing (median 1-year lag, mean 4.69-year lag) and has only 14 annual observations.

---

## 2. Time-Series Preparation Strategy

### 2.1 Annual Aggregation & Missing/Zero-Count Year Handling
Comparing candidate modeling windows (`data_utils.build_annual_release_series` reindexes chronologically and inserts `0` for missing calendar years):

| Window | Years | Zero-Count Years | Catalog Coverage | Assessment |
| :--- | :---: | :---: | :---: | :--- |
| Full span (`1925–2021`) | 97 | 23 (`23.7%`) | 8,790 (`100.00%`) | Useful for historical completeness; 23 early zeros distort variance and lag regression. |
| **Continuous era (`1958–2021`)** | **64** | **0 (`0.0%`)** | **8,767 (`99.74%`)** | **Recommended primary modeling window:** zero missing years and preserves 64 consecutive points. |
| Modern buildup (`1990–2021`) | 32 | 0 (`0.0%`) | 8,539 (`97.14%`) | Viable sensitivity window focusing on modern catalog depth. |
| 21st-century era (`2000–2021`) | 22 | 0 (`0.0%`) | 8,265 (`94.03%`) | Too short (`n=22`) for multi-parameter ARIMA or lag ML after differencing/lags. |

### 2.2 Trend, Autocorrelation, and Seasonality Assessment
Diagnostics computed on the continuous `1958–2021` series (visualized in [`outputs/time_series_diagnostics.png`](outputs/time_series_diagnostics.png)):
- **Strong Monotonic Trend:** Spearman rank correlation with year is `rho = 0.9595` (`1925–2021`), `rho = 0.9836` (`1958–2021`), and `rho = 0.9965` (`2000–2018`), confirming strong non-stationarity.
- **High Short-Lag Persistence (ACF, `1958–2021`):**
  - `total_titles`: Lag 1 = `0.9423`, Lag 2 = `0.8176`, Lag 3 = `0.6612`, Lag 4 = `0.5000`, decaying smoothly toward zero by Lag 10 (`0.1005`).
  - `movie_count`: Lag 1 = `0.9457`; `tv_show_count`: Lag 1 = `0.9084`.
- **Seasonality Finding (Critical):** **Annual data is NOT sufficient for seasonal forecasting.** At annual frequency (`1` observation per calendar year), there is no intra-year periodicity (monthly/quarterly), and `Dataset.csv` contains no release month or day. Consequently, seasonal models (SARIMA, seasonal Holt-Winters) are **inapplicable** to `release_year` forecasting.

### 2.3 Rolling Averages & Lag Features (Strictly Causal)
- **Rolling Averages:** Backward-looking (`center=False`) 3-year and 5-year rolling means smooth single-year volatility (e.g., in `2021`: actual `592`, 3-year causal mean `858.33`, 5-year causal mean `950.20`). Center-aligned rolling windows must never be used because they leak future observations.
- **Lag Features:** `lag_1` (`r = 0.9646`), `lag_2` (`r = 0.9067`), and `lag_3` (`r = 0.8264`) exhibit strong Pearson correlation with `total_titles` (`1958–2021`), leaving `60` effective training/validation rows when lags 1–3 and a 5-year rolling mean are constructed simultaneously.

### 2.4 Chronological Train/Test Split & Forecasting Horizons
- **No Random Splitting:** Random train/test splitting is strictly prohibited because it leaks future trend levels and serial dependence across adjacent years.
- **Primary Chronological Holdout (`1958–2021`):**
  - **Train:** `1958–2017` (`60` years)
  - **Test:** `2018–2021` (`4` years — evaluates generalization across the 2018 peak and post-2018 inflection/censoring).
- **Expanding-Window Cross-Validation:** Rolling origins ending at `2014, 2015, 2016, 2017, 2018, 2019, 2020` evaluating `h = 1..3`-year ahead errors.
- **Right-Censoring Sensitivity Split:** Train `1958–2016` / Test `2017–2019` to isolate pre-COVID, uncensored catalog dynamics from the 2020–2021 disruption and partial-2021 snapshot.
- **Forecasting Horizons:**
  - **Short-term (`1–3` years, e.g., `2022–2024`):** Recommended primary horizon.
  - **Medium-term (`4–5` years):** Secondary only with wide prediction intervals.
  - **Long-term (`>5` years):** Discouraged given `n=64` annual points and the recent 2018–2021 structural break.

---

## 3. Candidate Forecasting Approaches Evaluation

No models were trained in Milestone 1. Below is the suitability assessment for Milestone 2:

| Candidate Approach | Suitability | Strengths | Key Risks / Limitations | Milestone 2 Role |
| :--- | :--- | :--- | :--- | :--- |
| **Naive Baseline (Persistence)** | Essential Benchmark | Zero tuning, zero overfit; tough benchmark after 2018 trend reversal. | Flat multi-step forecasts; ignores slope. | **Mandatory Baseline** |
| **Moving Average (`k=3`, `k=5`)** | Baseline Benchmark | Dampens single-year spikes and partial-2021 drop. | Lags both rapid growth (2013–2018) and rapid contraction. | **Mandatory Baseline** |
| **Linear / Piecewise Trend** | Low (Global) / Moderate (Damped/Piecewise) | Interpretable slope over bounded periods. | Global linear fit fails on exponential surge + 2018 peak; unbounded extrapolation. | **Trend Benchmark Only** |
| **Exponential Smoothing (SES, Holt Linear & Damped)** | **High (Non-Seasonal)** | Weights recent regime shifts heavily; damped Holt curbs runaway extrapolation. | Seasonal Holt-Winters inapplicable; final-year censoring pulls slope down. | **Primary Statistical Candidate** |
| **ARIMA (Non-Seasonal `p,d,q`)** | **High (Non-Seasonal)** | Principled differencing (`d=1,2`) + AR persistence (`ACF lag-1 = 0.94`); analytical intervals. | Small `n=64` limits order complexity; SARIMA inapplicable; `statsmodels` not yet in root `.venv`. | **Primary Statistical Candidate** |
| **Lag-Based ML Regression (Ridge vs. Tree Ensembles)** | **Conditional / Secondary** | Can incorporate lags 1–3, rolling stats, and YoY diffs in one model. | Only ~60 rows after lags; **tree models (RF/GBDT) cannot extrapolate monotonic trends** beyond training max/min. | **Secondary Comparison (Regularized Linear on Differenced/Lag Features Only)** |

---

## 4. Key Limitations & Risks Identified

1. **Snapshot Right-Censoring (`2019–2021`):** Because `Dataset.csv` ends on `2021-09-25` and titles enter Netflix after a median 1-year lag (mean 4.69 years), recent `release_year` counts (especially `2021`) systematically undercount total future catalog representation for those release years.
2. **Structural Break (2018 Peak + COVID-19):** Total releases shift from exponential growth (`2010–2018`) to contraction (`2019–2021`), while Movies and TV Shows diverge in opposite directions.
3. **Small Annual Sample Size (`n=64` continuous years):** Limits model complexity and prohibits deep lag/tree architectures without strong regularization or differencing.
4. **Absence of Sub-Annual Granularity in `release_year`:** Prevents seasonal modeling on the primary forecasting target.
5. **Environment Note:** The shared root `.venv` currently contains `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, and `streamlit`, but does **not** include `statsmodels` (needed if `statsmodels` ARIMA/ETS classes are used in Milestone 2, unless implemented via `scipy` or approved package addition).

