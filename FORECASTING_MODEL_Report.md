# Task 5 – Milestone 2: Forecasting Model Report (`FORECASTING_MODEL_Report.md`)

**Project:** Netflix Trend Forecasting Model  
**Scope:** Milestone 2 – Data Preparation, Model Implementations & Hyperparameter Design  
**Code:** [`forecasting_models.py`](forecasting_models.py), [`data_utils.py`](data_utils.py)  
**Environment:** Shared root `.venv` with `statsmodels==0.15.0` added and documented in [`requirements.txt`](requirements.txt)

---

## 1. Data Preparation & Leakage Controls

- **Source & Integrity:** Loaded `dataset/Dataset.csv` (external read-only source, excluded from Git) strictly read-only (`8,790` rows, SHA-256 `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3`).
- **Modeling Window:** Reused `build_annual_release_series` over the continuous **1958–2021** era (`64` annual observations, `0` missing years, covering `8,767` / `99.74%` of catalog titles). Saved the synchronized series (`total_titles`, `movie_count`, `tv_show_count`) to [`outputs/annual_series_1958_2021.csv`](outputs/annual_series_1958_2021.csv).
- **Strict Separation of Dates:** All targets use original `release_year`, never `date_added`.
- **Zero Future Leakage:**
  - Chronological order is asserted prior to every split and model fit; random splitting is never used.
  - Lag features (`lag_1`, `lag_2`, `lag_3`) and rolling averages (`center=False` on `series.shift(1)`) are strictly causal so row $t$ depends exclusively on $\le t-1$.
  - Hyperparameter tuning for `Non-Seasonal ARIMA` and `Ridge Regression` runs solely inside the training partition without inspecting holdout observations.

---

## 2. Candidate Models Implemented

All eight models use a unified interface in [`forecasting_models.py`](forecasting_models.py) with non-negative count interpretation (`max(0.0, yhat)`):

| # | Model | Family | Hyperparameters / Formulation | Prediction Intervals |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Naive Persistence** | Baseline | $\hat{y}_{T+h} = y_T$ | Random-walk normal intervals ($\hat{\sigma}_{\Delta y}\sqrt{h}$) |
| 2 | **Moving Average (3-Year)** | Baseline | Mean of last 3 observed years | Empirical causal-MA residual normal intervals |
| 3 | **Moving Average (5-Year)** | Baseline | Mean of last 5 observed years | Empirical causal-MA residual normal intervals |
| 4 | **Simple Exponential Smoothing** | Statistical (`ETS(A,N,N)`) | MLE-optimized $\alpha$ (`0.9999` on `1958–2017` & `1958–2021`), no trend/seasonality | Analytical ETS state-space intervals (80% & 95%) |
| 5 | **Holt Linear Trend** | Statistical (`ETS(A,A,N)`) | MLE-optimized $\alpha$, $\beta$; additive trend, non-seasonal | Analytical ETS state-space intervals |
| 6 | **Holt Damped Trend** | Statistical (`ETS(A,Ad,N)`) | MLE-optimized $\alpha$, $\beta$, damping $\phi$ (`0.98` on Total `1958–2017`) | Analytical ETS state-space intervals |
| 7 | **Non-Seasonal ARIMA** | Statistical (`ARIMA(p,d,q)`) | Restrained search: $p, q \in \{0,1,2\}$ with $p+q \le 3$; $d \in \{1,2\}$ selected via training-era rolling CV MAE, $(p,q)$ via AICc within fixed $d$. `seasonal_order=(0,0,0,0)` | Analytical ARIMA forecast intervals |
| 8 | **Ridge Regression (Lag Features)** | ML Regression | `StandardScaler + Ridge(alpha)` on `lag_1..3` + `causal_roll_mean_3`; $\alpha \in \{0.1, 1, 10, 100\}$ tuned via training-only `TimeSeriesSplit(n_splits=3)` (`random_state=42`); recursive multi-step prediction | Approximate empirical residual intervals ($\hat{\sigma}_{\text{resid}}\sqrt{h}$) |

*Note:* Seasonal Holt-Winters and seasonal SARIMA were excluded as planned because annual release counts have one observation per year and contain no within-year seasonality.

---

## 3. Selected Training Hyperparameters (`1958–2017` Holdout Fit)

- **Simple Exponential Smoothing (`total_titles`):** $\alpha = 0.9999$, $\text{AICc} = 661.16$.
- **Holt Linear Trend (`total_titles`):** $\alpha = 0.9999$, $\beta = 0.5744$, $\text{AICc} = 619.51$.
- **Holt Damped Trend (`total_titles`):** $\alpha = 0.9999$, $\beta = 0.6047$, $\phi = 0.9800$, $\text{AICc} = 622.15$.
- **Non-Seasonal ARIMA (`total_titles`):** Training rolling CV chose $d=2$ (`CV MAE = 126.15` vs `131.70` for $d=1$); AICc selected **`ARIMA(2, 2, 0)`** (`AICc = 593.39`). For `movie_count`: **`ARIMA(0, 2, 2)`** (`AICc = 556.27`); for `tv_show_count`: **`ARIMA(0, 1, 2)`** (`AICc = 443.67`).
- **Ridge Regression (`total_titles`):** `TimeSeriesSplit` inside `1958–2017` (`57` supervised rows) selected $\alpha = 0.1$ (`CV MAE = 27.87`).

---

## 4. Saved Model Artifacts (`models/`)

Refitted on the full `1958–2021` series and persisted via `joblib`:
- [`models/total_selected_ses.joblib`](models/total_selected_ses.joblib) (Selected primary Total model)
- [`models/movie_reconciled_ses.joblib`](models/movie_reconciled_ses.joblib) & [`models/tv_show_reconciled_ses.joblib`](models/tv_show_reconciled_ses.joblib)
- [`models/movie_best_holdout.joblib`](models/movie_best_holdout.joblib) (`Moving Average (3-Year)`) & [`models/tv_show_best_holdout.joblib`](models/tv_show_best_holdout.joblib) (`Holt Linear Trend`)
- [`models/total_benchmark_arima.joblib`](models/total_benchmark_arima.joblib), [`models/total_benchmark_holt_damped.joblib`](models/total_benchmark_holt_damped.joblib), [`models/total_benchmark_ridge_lag.joblib`](models/total_benchmark_ridge_lag.joblib)

