## 🚀 Live Demo

Explore the deployed Netflix Trend Forecasting dashboard:

**[Open FlixScope AI](https://flixscope-ai.streamlit.app/)**

The interactive dashboard includes:
- Overview
- Historical Trends
- Model Comparison
- Forecast Explorer
- Movie vs TV Show Forecasts
- Methodology & Limitations

# Task 5: Netflix Trend Forecasting Explorer

Auspify Technologies Machine Learning Internship - **Netflix Trend Forecasting Model** (`task_5_netflix_trend_forecasting/`).

> **Important Notice:** The underlying catalog snapshot ends on **September 25, 2021**. All 2022-2024 outputs are **illustrative model-generated projections** based on historical catalog counts and are **not** verified Netflix release or acquisition figures.

---

## 1. Project Objective

Analyze historical Netflix catalog release patterns (1925-2021, 8,790 titles), design a leakage-free time-series preparation and chronological evaluation framework, compare baseline, statistical, and lag-regression forecasting models on the continuous 1958-2021 window (64 annual points), and serve an interactive dark-themed **Streamlit** explorer for historical trends, model benchmarks, and illustrative 2022-2024 projections.

---

## 2. Technologies

- **Language & Environment:** Python 3.10+ (tested on Python 3.14 in the shared workspace `.venv`)
- **Data & Scientific Stack:** `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `statsmodels==0.15.0`, `joblib==1.6.0`
- **Visualization & Dashboard:** `streamlit==1.67.0`, `altair==6.3.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`
- **Testing:** Python `unittest` + `streamlit.testing.v1.AppTest`

---

## 3. Forecasting Methodology

1. **Primary & Co-Primary Targets:**
   - **Primary:** Annual total catalog title counts by original `release_year` (`total_titles`).
   - **Co-Primary:** Annual `Movie` (`movie_count`) and `TV Show` (`tv_show_count`) release counts sharing the identical 1958-2021 annual index (0 missing years, 99.74% catalog coverage).
   - Original `release_year` is kept strictly separate from Netflix platform ingestion date (`date_added`, 2008-2021).
2. **Leakage Controls:**
   - Strictly chronological splits (no random train/test splitting).
   - Backward-looking causal lag and rolling features (`center=False` on shifted series).
   - All model tuning (ARIMA order search, Ridge regularization `alpha`) runs strictly within the training split.
3. **Chronological Validation:**
   - **Primary Holdout:** Train `1958-2017` (60 yrs) -> Test `2018-2021` (4 yrs).
   - **Training-Era Rolling-Origin CV:** Expanding-window origins `2011-2015` (horizon `h=2`, strictly `<= 2017`).
   - **Censoring Sensitivity Split:** Train `1958-2016` -> Test `2017-2019` (pre-COVID, uncensored check).

---

## 4. Model Evaluation Summary (`total_titles`, 2018-2021 Holdout)

| Model | Holdout MAE | Holdout RMSE | Holdout sMAPE | Holdout MASE |
| :--- | :---: | :---: | :---: | :---: |
| **Simple Exponential Smoothing (`ETS(A,N,N)`)** *(Selected)* | **157.75** | **229.79** | **18.11%** | **8.10** |
| Naive Persistence | 157.75 | 229.80 | 18.11% | 8.10 |
| Moving Average (3-Year) | 219.92 | 230.60 | 25.27% | 11.29 |
| Moving Average (5-Year) | 321.85 | 368.99 | 38.71% | 16.53 |
| Non-Seasonal ARIMA `(2,2,0)` | 517.69 | 659.54 | 43.55% | 26.58 |
| Holt Damped Trend | 533.94 | 661.77 | 44.89% | 27.42 |
| Holt Linear Trend | 560.14 | 692.14 | 46.34% | 28.76 |
| Ridge Regression (Lag Features) | 1,220.95 | 1,515.25 | 71.72% | 62.69 |

- **Selected Primary Model:** **Simple Exponential Smoothing** - ranked #1 on the 2018-2021 holdout, tied #1 on the 2017-2019 sensitivity split (`MAE = 167.70`), provides formal ETS state-space prediction intervals without extrapolating negative counts in 2023-2024, and reconciles `Movie + TV Show` SES projections to **`0.00` discrepancy** (`592.0` total = `277.0` Movies + `315.0` TV Shows).

---

## 5. Dashboard Features (`app.py`)

Six interactive dark-themed sections in **Netflix Trend Forecasting Explorer**:
1. **Overview** - Key observation metrics, holdout KPIs, target explanation, and 1958-2021 release history.
2. **Historical Trends** - Interactive year-range slider, content-type selector, causal 3-/5-year rolling averages, Movie vs. TV Show share chart, and multi-label genre trends.
3. **Model Comparison** - Interactive switching across Holdout (2018-2021), Training-Era Rolling CV (2011-2015), and Sensitivity (2017-2019), metric bar charts, selection rationale, and residual diagnostics.
4. **Forecast Explorer** - Persisted `models/total_selected_ses.joblib` projections (2022-2024) with 80% and 95% prediction interval bands and optional benchmark overlays.
5. **Movie vs TV Show Forecasts** - Reconciled SES projections vs. best-per-type comparison (`MA(3)` Movie + `Holt Linear` TV) with transparent discrepancy tables.
6. **Methodology & Limitations** - Full methodology documentation and snapshot right-censoring warning.

---

## 6. Project Structure & Key Scripts

- `data_utils.py` - Read-only dataset loading, SHA-256 verification, and annual aggregation helpers.
- `eda.py` - Exploratory data analysis, quality checks, summary JSON, and Milestone 1 charts.
- `forecasting_strategy.py` - Target evaluation, lag/ACF diagnostics, and strategy summary/charts.
- `forecasting_models.py` - Implementations of all 8 forecasting models and `joblib` persistence.
- `evaluate_forecasts.py` - Chronological holdout, rolling-origin CV, sensitivity split, and evaluation charts.
- `forecast_analysis.py` - Model selection, residual diagnostics, model artifact export, and 2022-2024 projections.
- `dashboard_data.py` - Read-only dashboard artifact loader and interactive genre series helper.
- `app.py` - Streamlit dashboard application (`Netflix Trend Forecasting Explorer`).
- `tests/` - Automated test suite (`test_milestone1.py`, `test_milestone2.py`, `test_app.py`).

---

## 7. Installation & Execution

### Option A: Standard Portable Setup (GitHub Clone)

1. Create and activate a virtual environment, then install exact dependencies from `requirements.txt`:

   **From inside `task_5_netflix_trend_forecasting/`:**
   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **From the parent workspace directory (`Netflix_Trend_Forecasting/`):**
   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   pip install -r task_5_netflix_trend_forecasting/requirements.txt
   ```

2. Run the dashboard or test suite with your activated environment:

   **From inside `task_5_netflix_trend_forecasting/`:**
   ```bash
   streamlit run app.py
   python -m unittest discover -s tests -v
   ```

   **From the parent workspace directory (`Netflix_Trend_Forecasting/`):**
   ```bash
   streamlit run task_5_netflix_trend_forecasting/app.py
   python -m unittest discover -s task_5_netflix_trend_forecasting/tests -v
   ```

### Option B: Shared Internship Workspace `.venv` (Without Creating Another Environment)

- **From `Netflix_Trend_Forecasting/` (Windows PowerShell):**
  ```powershell
  ..\.venv\Scripts\python.exe -m unittest discover -s task_5_netflix_trend_forecasting\tests -v
  ..\.venv\Scripts\streamlit.exe run task_5_netflix_trend_forecasting\app.py
  ```
- **From `task_5_netflix_trend_forecasting/` (Windows PowerShell):**
  ```powershell
  ..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ..\..\.venv\Scripts\streamlit.exe run app.py
  ```

### Optional Pipeline Regeneration (Only if `outputs/` or `models/` Need Rebuilding)

Raw `Dataset.csv` is excluded from Git via `.gitignore` and resolved automatically from `../dataset/Dataset.csv` (relative to `Netflix_Trend_Forecasting/`) or `../../dataset/Dataset.csv` (relative to `task_5_netflix_trend_forecasting/`). When `Dataset.csv` is present locally, the full pipeline can be regenerated from either directory:

- **From `task_5_netflix_trend_forecasting/`:**
  ```bash
  python eda.py
  python forecasting_strategy.py
  python evaluate_forecasts.py
  python forecast_analysis.py
  ```
- **From `Netflix_Trend_Forecasting/`:**
  ```bash
  python task_5_netflix_trend_forecasting/eda.py
  python task_5_netflix_trend_forecasting/forecasting_strategy.py
  python task_5_netflix_trend_forecasting/evaluate_forecasts.py
  python task_5_netflix_trend_forecasting/forecast_analysis.py
  ```

---

## 8. Key Limitations

- **Snapshot Right-Censoring (2021-09-25):** `Dataset.csv` ends on September 25, 2021, and titles enter Netflix after a median 1-year lag (mean `4.69` years), depressing recent `release_year` counts (especially `2021 = 592`).
- **Illustrative Projections Only:** All 2022-2024 outputs are historical-model projections, not verified Netflix release or acquisition totals.
- **Small Sample & Holdout (`n=64`, 4-year holdout):** Limits model complexity and strong generalization claims across structural regime breaks.
- **Residual Autocorrelation & Heteroskedasticity:** SES 1-step in-sample residuals exhibit positive autocorrelation (`Ljung-Box p < 0.001`) and scale heteroskedasticity (`Shapiro p < 0.001`), making nominal prediction intervals approximate.
