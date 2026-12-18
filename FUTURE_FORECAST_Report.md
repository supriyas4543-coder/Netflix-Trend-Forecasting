# Task 5 – Milestone 2: Illustrative Future Forecast Report (`FUTURE_FORECAST_Report.md`)

**Project:** Netflix Trend Forecasting Model  
**Scope:** Milestone 2 – Model-Generated Projections for 2022–2024 (Illustrative Only)  
**Outputs:** [`outputs/future_forecasts_2022_2024.csv`](outputs/future_forecasts_2022_2024.csv), [`outputs/forecast_analysis_summary.json`](outputs/forecast_analysis_summary.json), [`outputs/future_projections_2022_2024.png`](outputs/future_projections_2022_2024.png)

> **Important Disclaimer:** All values below are **model-generated projections** trained on historical Netflix catalog counts from `Dataset.csv` (`1958–2021`, snapshot ending **2021-09-25**). They are **not** verified Netflix releases, platform acquisitions, or global film/TV production statistics.

---

## 1. Selected Primary Projections (`total_titles`, Simple Exponential Smoothing)

Refitted on the continuous `1958–2021` series (`64` annual observations; `2021` observed count = `592`, SES $\alpha \approx 1.0$):

| Forecast Year | Point Projection | 80% Prediction Interval | 95% Prediction Interval | Interval Method |
| :---: | :---: | :---: | :---: | :--- |
| **2022** | **592.0** | `[496.5, 687.6]` | `[445.9, 738.2]` | ETS state-space |
| **2023** | **592.0** | `[456.9, 727.2]` | `[385.4, 798.7]` | ETS state-space |
| **2024** | **592.0** | `[426.5, 757.5]` | `[338.9, 845.1]` | ETS state-space |

---

## 2. Co-Primary Movie & TV Show Projections (`2022–2024`)

### 2.1 Reconciled Family (`Simple Exponential Smoothing` for Movie & TV Show)

| Year | Movie Projection (95% PI) | TV Show Projection (95% PI) | Movie + TV Sum | Direct Total SES | Discrepancy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2022** | `277.0` (`[168.7, 385.4]`) | `315.0` (`[263.8, 366.2]`) | `592.0` | `592.0` | `0.00` |
| **2023** | `277.0` (`[123.8, 430.2]`) | `315.0` (`[242.6, 387.4]`) | `592.0` | `592.0` | `0.00` |
| **2024** | `277.0` (`[89.4, 464.6]`) | `315.0` (`[226.4, 403.7]`) | `592.0` | `592.0` | `0.00` |

### 2.2 Type-Specific Best-Holdout Models (Unreconciled Comparison)
Using each type's #1 holdout performer (`Moving Average (3-Year)` for Movies; `Holt Linear Trend` for TV Shows):
- **Movies (`Moving Average 3-Yr`):** `475.7` titles/year across `2022–2024` (95% PI: `[299.4, 651.9]` in 2022 to `[170.4, 781.0]` in 2024).
- **TV Shows (`Holt Linear Trend`):** `272.5` (`2022`) $\rightarrow$ `187.9` (`2023`) $\rightarrow$ `103.3` (`2024`, 95% PI `[0.0, 241.0]` clipped at zero). Note how `2021`'s partial-year drop (`436 -> 315`) flips Holt's slope downward!
- **Reconciliation Discrepancy vs. Direct SES Total (`592.0`):** `+156.14` (`2022`), `+71.54` (`2023`), `-13.07` (`2024`). Per protocol, these separate projections are reported transparently without altering predictions to force agreement.

---

## 3. Secondary Total-Series Benchmarks (`2022–2024`, Clipped $\ge 0$)

| Benchmark Model | 2022 Point | 2023 Point (Raw) | 2024 Point (Raw) | Behavioral Note |
| :--- | :---: | :---: | :---: | :--- |
| Moving Average (3-Year) | `858.3` | `858.3` | `858.3` | Anchored to 2019–2021 levels (`1,030`, `953`, `592`) |
| Moving Average (5-Year) | `950.2` | `950.2` | `950.2` | Anchored to 2017–2021 levels |
| Non-Seasonal ARIMA | `342.5` | `210.1` | `210.1` | Steep downward adjustment after 2021 drop |
| Holt Damped Trend | `330.3` | `84.0` | `0.0` (`-126.8`) | Extrapolates 2018–2021 contraction below zero by 2024 |
| Holt Linear Trend | `285.2` | `0.0` (`-48.7`) | `0.0` (`-382.7`) | Linear negative extrapolation from 2021 censoring |
| Ridge Regression (Lag) | `208.4` | `0.0` (`-316.8`) | `0.0` (`-388.1`) | Recursive autoregressive overshoot into negative domain |

---

## 4. Uncertainty, Limitations, and Interpretation Guidance

1. **September 25, 2021 Right-Censoring Effect:** Because `2021` (`592` titles) reflects a partial catalog year and titles enter Netflix after a median 1-year acquisition lag, `2022–2024` SES point projections (`592.0`) inherit that censored baseline, whereas `Moving Average (3-Year)` (`858.3`) smooths across 2019–2021.
2. **Small Sample & Regime Shifts (`n=64`):** Only 64 annual observations (`1958–2021`) exist, dominated by a steep `2010–2018` rise and `2019–2021` drop. Multi-step uncertainty widens rapidly beyond 1–3 years.
3. **Homoskedastic Interval Assumption:** State-space SES intervals assume constant additive error variance across 1958–2021 and residual independence; since variance scaled up in modern years, actual uncertainty around `592` may exceed the nominal 95% bounds (`±146` to `±253`).
4. **Visualization:** See [`outputs/future_projections_2022_2024.png`](outputs/future_projections_2022_2024.png).

