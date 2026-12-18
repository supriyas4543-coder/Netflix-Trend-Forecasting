# Task 5 – Milestone 2: Forecasting Evaluation Report (`FORECASTING_EVALUATION_Report.md`)

**Project:** Netflix Trend Forecasting Model  
**Scope:** Milestone 2 – Chronological Validation, Metrics, Reconciliation & Model Selection  
**Scripts:** [`evaluate_forecasts.py`](evaluate_forecasts.py), [`forecast_analysis.py`](forecast_analysis.py)  
**Outputs:** [`outputs/evaluation_summary.json`](outputs/evaluation_summary.json), [`outputs/model_comparison_primary_holdout.csv`](outputs/model_comparison_primary_holdout.csv), [`outputs/rolling_origin_cv_summary.csv`](outputs/rolling_origin_cv_summary.csv), [`outputs/censoring_sensitivity_comparison.csv`](outputs/censoring_sensitivity_comparison.csv), [`outputs/residual_diagnostics_summary.csv`](outputs/residual_diagnostics_summary.csv)

---

## 1. Chronological Validation Design

1. **Primary Holdout Evaluation:** Train `1958–2017` (`60` years) $\rightarrow$ Test `2018–2021` (`4` years). Because the holdout spans only **4 observations** across a major structural shift (2018 peak `1,146`, COVID-19 disruptions, and the September 25, 2021 snapshot cutoff), holdout metrics are interpreted cautiously and not claimed as strong long-term generalization proof.
2. **Training-Era Rolling-Origin CV (Leak-Free):** Expanding-window origins `2011, 2012, 2013, 2014, 2015` predicting $h = 2$ steps ahead strictly inside `1958–2017` (`10` evaluation points; `2018–2021` never touched).
3. **Censoring Sensitivity Analysis:** Train `1958–2016` (`59` years) $\rightarrow$ Test `2017–2019` (`3` years), isolating pre-COVID, uncensored release dynamics from the 2020–2021 contraction and partial-2021 snapshot.

---

## 2. Primary Target (`total_titles`) Model Comparison

### 2.1 Primary Holdout (`2018–2021`) vs. Sensitivity (`2017–2019`) vs. Training Rolling CV (`2011–2015`)

| Model | Holdout MAE (`18–21`) | Holdout RMSE (`18–21`) | Holdout sMAPE (`18–21`) | Holdout MASE | Sensitivity MAE (`17–19`) | Sensitivity RMSE (`17–19`) | Train-Era CV MAE (`11–15`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple Exponential Smoothing** | **157.75** | **229.79** | **18.11%** | **8.10** | 167.70 | 176.39 | 222.61 |
| Naive Persistence | 157.75 | 229.80 | 18.11% | 8.10 | **167.67** | **176.36** | 222.60 |
| Moving Average (3-Year) | 219.92 | 230.60 | 25.27% | 11.29 | 466.00 | 469.20 | 284.33 |
| Moving Average (5-Year) | 321.85 | 368.99 | 38.71% | 16.53 | 602.67 | 605.14 | 322.68 |
| Non-Seasonal ARIMA | 517.69 | 659.54 | 43.55% | 26.58 | 1,078.86 | 1,260.53 | 126.15 |
| Holt Damped Trend | 533.94 | 661.77 | 44.89% | 27.42 | 501.45 | 571.33 | 142.19 |
| Holt Linear Trend | 560.14 | 692.14 | 46.34% | 28.76 | 524.29 | 598.06 | 140.38 |
| Ridge Regression (Lag Features) | 1,220.95 | 1,515.25 | 71.72% | 62.69 | 1,800.99 | 2,186.84 | **113.52** |

### Key Analytical Finding
- **Growth-Era vs. Inflection Contrast:** Inside `2011–2017`, `Ridge` (`113.52` MAE) and `ARIMA` (`126.15` MAE) led because catalog volume grew exponentially every year. However, across **both** the `2018–2021` holdout **and** the pre-COVID `2017–2019` sensitivity window, every trend-extrapolating model (`Ridge`, `ARIMA d=2`, `Holt Linear`, `Holt Damped`) severely overshot once growth plateaued in `2017–2018` and reversed in `2019–2021`.
- **Why MASE > 1:** In-sample 1-step naive differences averaged only `~19.5` titles/year across `1958–2017` (due to low pre-2000 volumes), whereas `2018–2021` exhibits `~100–360`-title annual swings.

Visualizations: [`outputs/actual_vs_predicted_holdout.png`](outputs/actual_vs_predicted_holdout.png), [`outputs/forecast_error_comparison.png`](outputs/forecast_error_comparison.png).

---

## 3. Movie and TV Show Comparisons & Reconciliation

### 3.1 Holdout Performance (`2018–2021`) by Content Type

| Target Series | #1 Model | MAE | RMSE | sMAPE | #2 Model (MAE) | SES Holdout MAE / RMSE |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`movie_count`** | **Moving Average (3-Year)** | **151.50** | **189.05** | **29.54%** | Moving Average (5-Year) (`179.20`) | `217.49` / `281.54` |
| **`tv_show_count`** | **Holt Linear Trend** | **70.27** | **77.12** | **18.89%** | Holt Damped Trend (`81.68`) | `116.75` / `124.66` |

- **Divergent Regime:** Movies peaked in `2018` (`767`) and dropped sharply (`277` in `2021`), favoring smoothing (`Moving Average (3-Year)`). TV Shows continued rising through `2020` (`436`), allowing `Holt Linear Trend` to track `2018–2020` accurately before `2021` dipped (`315`).
- **Additive Reconciliation (`Movie + TV Show` vs. `Total`, `2018–2021` Holdout):**
  - Linear/level-additive models (`Naive Persistence`, `Moving Average 3-Yr`, `Moving Average 5-Yr`, and `Simple Exponential Smoothing`) reconcile to **`0.00` titles** max discrepancy (`SES` sum `1029.99` vs direct `1029.99`).
  - Independent nonlinear/trend models do **not** sum to their direct total counterparts: `Holt Damped` max discrepancy = **`62.83`** titles, `Ridge` = **`172.62`**, `Holt Linear` = **`185.61`**, `Non-Seasonal ARIMA` = **`250.27`**. Discrepancies are documented explicitly in [`outputs/type_reconciliation_check.csv`](outputs/type_reconciliation_check.csv) without altering predictions.

Visualization: [`outputs/movie_tv_forecast_comparison.png`](outputs/movie_tv_forecast_comparison.png).

---

## 4. Residual Diagnostics & Final Model Selection

In-sample residual diagnostics (`1958–2021` refits, [`outputs/forecast_residuals_diagnostics.png`](outputs/forecast_residuals_diagnostics.png)):
- `Non-Seasonal ARIMA` (`Ljung-Box p = 0.1685` at lag 5, `0.2660` at lag 10) and `Ridge` (`p = 0.3945`, `0.7186`) pass white-noise autocorrelation tests in-sample (`std = 50.1` and `48.4`), whereas `SES` (`std = 74.6`, `mean = +9.22`, `Ljung-Box p < 0.001`) retains residual autocorrelation from the 2010–2018 ramp-up and fails Shapiro normality (`p < 0.001`) due to scale heteroskedasticity.
- Despite cleaner in-sample residual autocorrelation, `ARIMA`, `Ridge`, and `Holt` fail out-of-sample across both the `2018–2021` holdout and the `2017–2019` sensitivity split—and project **negative counts** in `2023–2024` when refit through `2021`.

### Selected Primary Model: **Simple Exponential Smoothing (`ETS(A,N,N)`)**
Selected on multi-criteria evidence:
1. **#1 on Primary Holdout (`2018–2021`):** Lowest MAE (`157.75`), RMSE (`229.79`), sMAPE (`18.11%`), and MASE (`8.10`).
2. **Robustness on Uncensored Sensitivity Split (`2017–2019`):** Ties #1 (`MAE = 167.70`, `RMSE = 176.39`, `sMAPE = 16.89%`).
3. **Formal State-Space Prediction Intervals & Non-Negativity:** Generates positive 80%/95% intervals without extrapolating the Sep 2021 snapshot dip below zero.
4. **Co-Primary Reconciliation:** Movie + TV Show SES forecasts sum exactly (`0.00` discrepancy) to the Total SES forecast.

