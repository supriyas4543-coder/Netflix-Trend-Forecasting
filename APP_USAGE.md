# Application Usage Guide (`APP_USAGE.md`)

**Application:** `Netflix Trend Forecasting Explorer` (`app.py`)

---

## 1. Prerequisites & Launching the App

Install dependencies from `requirements.txt` (or use the shared workspace `.venv` if working inside the internship repository):

### From the Project Directory (`task_5_netflix_trend_forecasting/`)
```bash
streamlit run app.py
```
*(With the shared Windows workspace `.venv`: `..\..\.venv\Scripts\streamlit.exe run app.py`)*

### From the Parent Directory (`Netflix_Trend_Forecasting/`)
```bash
streamlit run task_5_netflix_trend_forecasting/app.py
```
*(With the shared Windows workspace `.venv`: `..\.venv\Scripts\streamlit.exe run task_5_netflix_trend_forecasting\app.py`)*

### Optional Pipeline Regeneration (Only if Artifacts Are Missing)
The dashboard reads pre-computed Milestone 1 & 2 artifacts under `outputs/` and `models/` without retraining models at runtime. If you have the external read-only `Dataset.csv` locally and want to regenerate artifacts:

**From `task_5_netflix_trend_forecasting/`:**
```bash
python eda.py
python forecasting_strategy.py
python evaluate_forecasts.py
python forecast_analysis.py
```

**From `Netflix_Trend_Forecasting/`:**
```bash
python task_5_netflix_trend_forecasting/eda.py
python task_5_netflix_trend_forecasting/forecasting_strategy.py
python task_5_netflix_trend_forecasting/evaluate_forecasts.py
python task_5_netflix_trend_forecasting/forecast_analysis.py
```

---

## 2. Section-by-Section Walkthrough

1. **Overview:**
   - Displays the 1958-2021 window (64 annual observations), selected model (`Simple Exponential Smoothing`), and 2018-2021 holdout metrics (`MAE 157.75`, `RMSE 229.79`, `sMAPE 18.11%`) loaded directly from persisted JSON artifacts.
   - Visualizes historical `Total`, `Movie`, and `TV Show` annual release trajectories.

2. **Historical Trends:**
   - **Year Range Slider:** Zoom into any sub-interval inside 1958-2021 (default 1990-2021).
   - **Content Type View:** Switch between `All (Total + Split)`, `Total Only`, `Movies Only`, `TV Shows Only`, or `Movie vs TV Show`.
   - **Causal Rolling Means:** Toggle strictly backward-looking (`center=False`) 3-year and 5-year rolling averages.
   - **Genre Trends:** Multi-select up to top 20 `listed_in` categories dynamically filtered by year range and content type (requires local `Dataset.csv`).

3. **Model Comparison:**
   - Switch between **Primary Holdout (2018-2021)**, **Training-Era Rolling-Origin CV (2011-2015, `h=2`)**, and **Censoring Sensitivity (2017-2019)**.
   - Compare all 8 models across `MAE`, `RMSE`, `sMAPE`, and `MASE`, inspect the bar comparison chart, read the SES selection rationale, and expand in-sample residual diagnostics.

4. **Forecast Explorer:**
   - Inspect saved 2022-2024 Simple Exponential Smoothing projections (`592.0` titles/yr) with `80%` and `95%` prediction interval bands.
   - Adjust the horizon (1, 2, or 3 years), adjust history start year, and optionally overlay saved benchmark projections (`Moving Average`, `Non-Seasonal ARIMA`, `Holt`, `Ridge`).
   - All projected counts are illustrative historical-model projections, not verified Netflix release or acquisition figures.

5. **Movie vs TV Show Forecasts:**
   - Compare historical Movie and TV Show trajectories alongside reconciled `SES` projections (`277.0 + 315.0 = 592.0`, `0.00` discrepancy) and best-per-type models (`Moving Average (3-Year)` for Movies, `Holt Linear Trend` for TV Shows) with their exact unadjusted discrepancies (`+156.14`, `+71.54`, `-13.07`).

6. **Methodology & Limitations:**
   - Reviews annual aggregation, chronological validation, benchmark vs. statistical model trade-offs, prediction interval assumptions, right-censoring through `2021-09-25`, residual autocorrelation/heteroskedasticity, and the 4-year holdout limitation.

---

## 3. Running Automated Tests

**From `task_5_netflix_trend_forecasting/`:**
```bash
python -m unittest discover -s tests -v
```

**From `Netflix_Trend_Forecasting/`:**
```bash
python -m unittest discover -s task_5_netflix_trend_forecasting/tests -v
```

This runs `test_milestone1.py`, `test_milestone2.py`, and `test_app.py` (including headless Streamlit `AppTest` verification across all six navigation sections and SHA-256 verification of the external `Dataset.csv`).
