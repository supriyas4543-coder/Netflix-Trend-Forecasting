"""Task 5 Milestone 1: Time-Series Preparation & Forecasting Strategy Analysis.

This module performs descriptive time-series diagnostics and strategy evaluation
without training forecasting models or generating future predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from data_utils import (
    EXPECTED_DATASET_SHA256,
    build_annual_added_series,
    build_annual_release_series,
    compute_file_sha256,
    ensure_outputs_dir,
    explode_multivalue_column,
    load_dataset_readonly,
    parse_date_added,
)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
TEAL = "#008080"
AMBER = "#D97706"
SLATE = "#564D4D"


def compute_sample_acf(series: pd.Series, max_lag: int = 10) -> dict[int, float]:
    """Compute sample autocorrelation for lags 1..max_lag without fitting a model."""
    values = series.astype(float).to_numpy()
    n = len(values)
    if n < 3:
        return {}
    centered = values - values.mean()
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return {lag: 0.0 for lag in range(1, min(max_lag, n - 1) + 1)}

    acf: dict[int, float] = {}
    for lag in range(1, min(max_lag, n - 1) + 1):
        num = float(np.dot(centered[:-lag], centered[lag:]))
        acf[lag] = round(num / denom, 4)
    return acf


def evaluate_forecasting_targets(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Targets A, B, C, and D across availability, continuity, and feasibility."""
    annual_full = build_annual_release_series(df, fill_missing_years=True)
    annual_cont = annual_full[annual_full["year"] >= 1958].reset_index(drop=True)
    annual_added = build_annual_added_series(parse_date_added(df), fill_missing_years=True)

    # Target C: Genre-wise annual release sparsity over continuous 1958-2021 and 2000-2021
    exploded_genres = explode_multivalue_column(df, "listed_in", exclude_placeholders=True)
    genre_counts = exploded_genres["listed_in"].value_counts()
    genre_pivot_cont = (
        exploded_genres[exploded_genres["release_year"] >= 1958]
        .groupby(["release_year", "listed_in"])
        .size()
        .unstack(fill_value=0)
        .reindex(range(1958, 2022), fill_value=0)
    )
    genre_zero_fractions = (genre_pivot_cont == 0).mean(axis=0)
    genre_pivot_modern = genre_pivot_cont.loc[2000:2021]
    genre_modern_zero_fractions = (genre_pivot_modern == 0).mean(axis=0)

    movie_tv_corr = float(annual_cont["movie_count"].corr(annual_cont["tv_show_count"]))
    post_2018_rows = annual_full[annual_full["year"] >= 2018][
        ["year", "total_titles", "movie_count", "tv_show_count"]
    ].to_dict(orient="records")

    return {
        "recommended_primary_target": {
            "target_id": "Target A (Primary) + Target B (Co-Primary Disaggregation)",
            "primary_series": "Annual Netflix catalog title counts by original release_year (total_titles)",
            "secondary_disaggregation": [
                "Annual Movie release counts by release_year (movie_count)",
                "Annual TV Show release counts by release_year (tv_show_count)",
            ],
            "justification": [
                "Longest temporal span (1925–2021, 97 calendar years; 64 continuous observed years 1958–2021) vs only 14 annual points for date_added (2008–2021).",
                "Zero missing values in release_year across all 8,790 titles and exact additive reconciliation (movie_count + tv_show_count == total_titles).",
                "Target B captures the critical 2018–2021 structural shift where Movie counts declined after 2018 (767 to 277) while TV Show counts peaked in 2020 (436) and surpassed Movies in 2021 (315 vs 277).",
                "Target C (42 individual genres) suffers from heavy zero-inflation in long-tail genres and double-counting from multi-label listed_in tags.",
                "Target D (date_added year) measures Netflix platform ingestion rather than content release history and is strictly separated as an optional acquisition analysis.",
            ],
        },
        "target_evaluations": {
            "A_annual_total_by_release_year": {
                "span_years": [int(annual_full["year"].min()), int(annual_full["year"].max())],
                "total_calendar_years": int(len(annual_full)),
                "zero_count_years": int((annual_full["total_titles"] == 0).sum()),
                "continuous_era_start": 1958,
                "continuous_era_length": int(len(annual_cont)),
                "peak_year": int(annual_full.loc[annual_full["total_titles"].idxmax(), "year"]),
                "peak_count": int(annual_full["total_titles"].max()),
                "feasibility": "High (primary series)",
            },
            "B_annual_movie_and_tv_release_counts": {
                "movie_total": int(annual_full["movie_count"].sum()),
                "tv_show_total": int(annual_full["tv_show_count"].sum()),
                "continuous_era_corr_movie_vs_tv": round(movie_tv_corr, 4),
                "movie_zero_years_1958_2021": int((annual_cont["movie_count"] == 0).sum()),
                "tv_zero_years_1958_2021": int((annual_cont["tv_show_count"] == 0).sum()),
                "recent_regime_shift_2018_2021": post_2018_rows,
                "feasibility": "High (co-primary stratified series; reveals Movie vs TV Show divergence)",
            },
            "C_genre_wise_annual_release_counts": {
                "unique_genres": int(len(genre_counts)),
                "multi_label_double_counting": True,
                "median_zero_fraction_1958_2021": round(float(genre_zero_fractions.median()), 4),
                "median_zero_fraction_2000_2021": round(float(genre_modern_zero_fractions.median()), 4),
                "genres_with_gt_50pct_zeros_1958_2021": int((genre_zero_fractions > 0.5).sum()),
                "top_5_genres_zero_fraction_2000_2021": {
                    str(g): round(float(genre_modern_zero_fractions[g]), 4)
                    for g in genre_counts.head(5).index
                    if g in genre_modern_zero_fractions
                },
                "feasibility": "Low-to-Moderate (viable only for top 5–6 broad genres; sparse long tail)",
            },
            "D_annual_additions_by_date_added_year": {
                "span_years": [int(annual_added["year"].min()), int(annual_added["year"].max())],
                "total_calendar_years": int(len(annual_added)),
                "peak_added_year": int(annual_added.loc[annual_added["total_added"].idxmax(), "year"]),
                "peak_added_count": int(annual_added["total_added"].max()),
                "partial_final_year_warning": "2021 additions end on 2021-09-25 (~9 months of data).",
                "feasibility": "Low as standalone annual series (n=14 points); separate optional acquisition analysis only",
            },
        },
    }


def evaluate_time_series_preparation(df: pd.DataFrame) -> dict[str, Any]:
    """Assess aggregation windows, zero-count handling, trend/seasonality, lags, and splits."""
    annual_full = build_annual_release_series(df, fill_missing_years=True)
    annual_cont = annual_full[annual_full["year"] >= 1958].reset_index(drop=True)
    annual_modern = annual_full[annual_full["year"] >= 2000].reset_index(drop=True)

    # Diagnostic rolling and lag columns on continuous 1958-2021 series (strictly causal)
    diag = annual_cont.copy()
    diag["rolling_mean_3y"] = diag["total_titles"].rolling(window=3, center=False).mean()
    diag["rolling_mean_5y"] = diag["total_titles"].rolling(window=5, center=False).mean()
    diag["rolling_std_5y"] = diag["total_titles"].rolling(window=5, center=False).std()
    for lag in (1, 2, 3):
        diag[f"lag_{lag}"] = diag["total_titles"].shift(lag)

    lag_correlations = {
        f"lag_{lag}": round(float(diag["total_titles"].corr(diag[f"lag_{lag}"])), 4)
        for lag in (1, 2, 3)
    }

    # Trend diagnostics (Spearman monotonic test)
    rho_full, p_full = stats.spearmanr(annual_full["year"], annual_full["total_titles"])
    rho_cont, p_cont = stats.spearmanr(annual_cont["year"], annual_cont["total_titles"])
    growth_era = annual_full[annual_full["year"].between(2000, 2018)]
    rho_growth, p_growth = stats.spearmanr(growth_era["year"], growth_era["total_titles"])

    window_comparison = []
    total_catalog = len(df)
    for label, sub in [
        ("Full span (1925–2021)", annual_full),
        ("Continuous era (1958–2021)", annual_cont),
        ("Modern streaming buildup (1990–2021)", annual_full[annual_full["year"] >= 1990]),
        ("21st-century era (2000–2021)", annual_modern),
    ]:
        titles_covered = int(sub["total_titles"].sum())
        window_comparison.append(
            {
                "window": label,
                "start_year": int(sub["year"].min()),
                "end_year": int(sub["year"].max()),
                "num_years": int(len(sub)),
                "zero_count_years": int((sub["total_titles"] == 0).sum()),
                "titles_covered": titles_covered,
                "catalog_coverage_pct": round(titles_covered / total_catalog * 100.0, 2),
            }
        )

    # Proposed chronological validation design (no model training performed)
    chronological_splits = {
        "random_split_allowed": False,
        "random_split_reason": (
            "Random splitting leaks future trend levels and lag dependencies into training "
            "and invalidates forecast error evaluation."
        ),
        "primary_holdout_split": {
            "modeling_window": "1958–2021 (64 continuous annual observations)",
            "train_years": [1958, 2017],
            "train_count": 60,
            "test_years": [2018, 2021],
            "test_count": 4,
            "note": "Captures the 2018 peak and 2019–2021 decline/right-censoring regime.",
        },
        "expanding_window_cv_origins": [
            {"train_end": yr, "val_years": [yr + 1, min(yr + 3, 2021)], "horizon": min(3, 2021 - yr)}
            for yr in range(2014, 2021)
        ],
        "censoring_sensitivity_split": {
            "train_years": [1958, 2016],
            "test_years": [2017, 2019],
            "purpose": "Evaluate pre-COVID / uncensored catalog dynamics separately from 2020–2021 disruption and partial 2021 snapshot.",
        },
        "forecast_horizons": {
            "short_term_recommended": "1 to 3 years (2022–2024 relative to 2021 catalog cutoff)",
            "medium_term_cautious": "4 to 5 years (wide uncertainty intervals due to structural break)",
            "long_term_discouraged": ">5 years (unsupported on ~64 annual points with strong regime shifts)",
        },
    }

    return {
        "window_comparison": window_comparison,
        "trend_and_seasonality": {
            "spearman_full_1925_2021": {"rho": round(float(rho_full), 4), "p_value": float(p_full)},
            "spearman_continuous_1958_2021": {"rho": round(float(rho_cont), 4), "p_value": float(p_cont)},
            "spearman_growth_2000_2018": {"rho": round(float(rho_growth), 4), "p_value": float(p_growth)},
            "acf_total_1958_2021": compute_sample_acf(annual_cont["total_titles"], max_lag=10),
            "acf_movie_1958_2021": compute_sample_acf(annual_cont["movie_count"], max_lag=10),
            "acf_tv_show_1958_2021": compute_sample_acf(annual_cont["tv_show_count"], max_lag=10),
            "annual_seasonality_sufficient": False,
            "seasonality_assessment": (
                "Annual aggregation yields 1 observation per calendar year and no sub-annual release "
                "month/day exists in Dataset.csv. Therefore, intra-year seasonality (monthly/quarterly) "
                "cannot be estimated from release_year, and seasonal models (SARIMA, seasonal Holt-Winters) "
                "are not applicable to annual release counts."
            ),
        },
        "rolling_and_lag_diagnostics_1958_2021": {
            "lag_pearson_correlations": lag_correlations,
            "effective_rows_with_lags_1_to_3_and_roll5": int(
                diag.dropna(subset=["lag_1", "lag_2", "lag_3", "rolling_mean_5y"]).shape[0]
            ),
            "latest_observed_diagnostics_2017_2021": diag[diag["year"] >= 2017][
                ["year", "total_titles", "rolling_mean_3y", "rolling_mean_5y", "lag_1", "lag_2", "lag_3"]
            ]
            .round(2)
            .to_dict(orient="records"),
        },
        "chronological_validation_and_horizons": chronological_splits,
    }


def evaluate_candidate_approaches() -> list[dict[str, Any]]:
    """Evaluate suitability of candidate forecasting approaches without training models."""
    return [
        {
            "approach": "Naive Baseline (Last Value / Persistence)",
            "suitability": "Essential Benchmark",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Zero hyperparameters and zero overfitting risk on n=64 annual points.",
                "Strong sanity check when post-2018 series reverses prior exponential growth.",
            ],
            "limitations": [
                "Cannot project trend direction or inflection points; flat multi-step forecasts.",
            ],
            "recommendation": "Include as mandatory baseline benchmark in Milestone 2.",
        },
        {
            "approach": "Moving Average Forecasting (k=3, k=5 years)",
            "suitability": "Baseline / Smoothing Benchmark",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Dampens single-year spikes and partial-2021 noise.",
                "Simple, transparent, and robust on short series.",
            ],
            "limitations": [
                "Lags behind rapid monotonic growth (2010–2018) and rapid downturns (2019–2021).",
            ],
            "recommendation": "Include 3-year and 5-year causal moving averages as benchmark baselines.",
        },
        {
            "approach": "Linear / Piecewise-Linear Trend Model",
            "suitability": "Low-to-Moderate (Global Linear) / Moderate (Damped or Piecewise)",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Interpretable long-run slope over focused modern windows.",
            ],
            "limitations": [
                "Global linear fit over 1958–2021 severely underfits the post-2010 surge and misses the 2018 peak.",
                "Unbounded linear extrapolation is unrealistic after 2018–2021 contraction.",
            ],
            "recommendation": "Evaluate only as a simple trend benchmark or damped/piecewise variant; avoid global linear extrapolation.",
        },
        {
            "approach": "Exponential Smoothing (SES & Holt's Linear / Damped Trend)",
            "suitability": "High (Non-Seasonal Variants Only)",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Adapts level and local trend smoothly by weighting recent years more heavily.",
                "Damped Holt's trend avoids runaway extrapolation across 2018–2021 inflection.",
            ],
            "limitations": [
                "Seasonal Holt-Winters is inapplicable because annual release_year series has no sub-annual seasonality.",
                "Single-year shocks (2021 right-censoring) strongly influence final smoothed slope.",
            ],
            "recommendation": "Primary statistical candidate (SES, Holt's linear, and Holt's damped trend).",
        },
        {
            "approach": "ARIMA (Non-Seasonal p,d,q)",
            "suitability": "High (Non-Seasonal ARIMA; SARIMA Excluded)",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Principled handling of non-stationarity via differencing (d=1 or d=2) and autoregressive persistence (strong lag-1 ACF).",
                "Provides analytical prediction intervals for 1–3 year horizons.",
            ],
            "limitations": [
                "Requires care on n=64 annual points; high-order (p,q) risks overfitting.",
                "Requires checking whether statsmodels/pmdarima will be added in Milestone 2 or implemented cleanly.",
            ],
            "recommendation": "Primary statistical candidate alongside Exponential Smoothing (restrict to low-order non-seasonal ARIMA).",
        },
        {
            "approach": "ML Regression with Lag-Based Features (Ridge / ElasticNet vs Tree Ensembles)",
            "suitability": "Conditional / Secondary (Linear Regularized Only; Caution on Trees)",
            "applicable_targets": ["Total", "Movie", "TV Show"],
            "strengths": [
                "Can combine lags (t-1, t-2, t-3), rolling means, and YoY differences in a supervised tabular frame.",
                "Regularized linear models (Ridge) can extrapolate trends smoothly when differenced.",
            ],
            "limitations": [
                "Small sample size: 1958–2021 yields <=59 rows after 5-year rolling/lag creation; 2000–2021 yields <=17 rows.",
                "Tree-based models (Random Forest, Gradient Boosting) cannot extrapolate beyond observed training target ranges.",
            ],
            "recommendation": "Test Ridge Regression on differenced/lag features only as a secondary comparison if sample size permits; avoid un-differenced tree extrapolation.",
        },
    ]


def generate_strategy_charts(df: pd.DataFrame, outputs_dir: Path) -> list[Path]:
    """Generate diagnostic visualizations for targets and time-series preparation."""
    annual_full = build_annual_release_series(df, fill_missing_years=True)
    annual_cont = annual_full[annual_full["year"] >= 1958].reset_index(drop=True)
    annual_added = build_annual_added_series(parse_date_added(df), fill_missing_years=True)
    exploded_genres = explode_multivalue_column(df, "listed_in", exclude_placeholders=True)
    top3_genres = exploded_genres["listed_in"].value_counts().head(3).index.tolist()
    genre_series = (
        exploded_genres[
            exploded_genres["listed_in"].isin(top3_genres)
            & exploded_genres["release_year"].between(2000, 2021)
        ]
        .groupby(["release_year", "listed_in"])
        .size()
        .unstack(fill_value=0)
        .reindex(range(2000, 2022), fill_value=0)
    )

    created: list[Path] = []

    # Chart 1: Target Comparison Overview (Targets A, B, C, D)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(annual_full["year"], annual_full["total_titles"], color=NETFLIX_RED, linewidth=2)
    axes[0, 0].axvspan(1925, 1957, color=SLATE, alpha=0.15, label="Intermittent era (23 zero yrs)")
    axes[0, 0].set_title("Target A: Annual Total Titles by Release Year (1925–2021)")
    axes[0, 0].set_xlabel("Release Year")
    axes[0, 0].set_ylabel("Titles")
    axes[0, 0].legend(fontsize=8.5)

    modern_b = annual_full[annual_full["year"] >= 2000]
    axes[0, 1].plot(modern_b["year"], modern_b["movie_count"], marker="o", markersize=3.5, color=NETFLIX_RED, label="Movie")
    axes[0, 1].plot(modern_b["year"], modern_b["tv_show_count"], marker="s", markersize=3.5, color=TEAL, label="TV Show")
    axes[0, 1].set_title("Target B: Movie vs TV Show Release Counts (2000–2021)")
    axes[0, 1].set_xlabel("Release Year")
    axes[0, 1].set_ylabel("Titles")
    axes[0, 1].legend(fontsize=8.5)

    for col in genre_series.columns:
        axes[1, 0].plot(genre_series.index, genre_series[col], marker="o", markersize=3, label=col)
    axes[1, 0].set_title("Target C: Top 3 Genre Annual Release Counts (2000–2021)")
    axes[1, 0].set_xlabel("Release Year")
    axes[1, 0].set_ylabel("Genre Mentions")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].bar(annual_added["year"], annual_added["total_added"], color=AMBER, alpha=0.85)
    axes[1, 1].set_title("Target D (Optional): Catalog Additions by date_added Year (2008–2021)")
    axes[1, 1].set_xlabel("Added Year (2021 ends Sep 25)")
    axes[1, 1].set_ylabel("Titles Added")

    fig.tight_layout()
    p1 = outputs_dir / "target_comparison_overview.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # Chart 2: Time-Series Preparation & Diagnostics (Rolling averages, ACF, Chronological Split)
    diag = annual_cont.copy()
    diag["roll_3y"] = diag["total_titles"].rolling(3).mean()
    diag["roll_5y"] = diag["total_titles"].rolling(5).mean()
    acf_vals = compute_sample_acf(diag["total_titles"], max_lag=10)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].plot(diag["year"], diag["total_titles"], color=CHARCOAL, linewidth=1.6, label="Annual Total")
    axes[0].plot(diag["year"], diag["roll_3y"], color=NETFLIX_RED, linestyle="--", linewidth=1.8, label="3-Year Causal Rolling Mean")
    axes[0].plot(diag["year"], diag["roll_5y"], color=TEAL, linestyle="-.", linewidth=1.8, label="5-Year Causal Rolling Mean")
    axes[0].axvspan(2017.5, 2021.5, color=AMBER, alpha=0.18, label="Proposed Test Holdout (2018–2021)")
    axes[0].set_title("Continuous Series (1958–2021), Causal Rolling Means & Split Window")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Titles Released")
    axes[0].legend(fontsize=8)

    lags = list(acf_vals.keys())
    corrs = list(acf_vals.values())
    conf_bound = 1.96 / np.sqrt(len(diag))
    axes[1].bar(lags, corrs, color=TEAL, alpha=0.85, width=0.6)
    axes[1].axhline(conf_bound, color=NETFLIX_RED, linestyle="--", linewidth=1, label=f"95% White-Noise Bound (±{conf_bound:.2f})")
    axes[1].axhline(-conf_bound, color=NETFLIX_RED, linestyle="--", linewidth=1)
    axes[1].axhline(0, color=CHARCOAL, linewidth=0.8)
    axes[1].set_xticks(lags)
    axes[1].set_title("Sample Autocorrelation (ACF) — Continuous 1958–2021 Series")
    axes[1].set_xlabel("Lag (Years)")
    axes[1].set_ylabel("Sample Autocorrelation")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    p2 = outputs_dir / "time_series_diagnostics.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    return created


def run_forecasting_strategy(outputs_dir: Path | None = None) -> tuple[dict[str, Any], list[Path], Path]:
    """Run Milestone 1 forecasting strategy diagnostics and save summary + charts."""
    out = outputs_dir if outputs_dir is not None else ensure_outputs_dir()
    df, dataset_path, sha256 = load_dataset_readonly(verify_checksum=True)

    strategy_summary = {
        "dataset_sha256": sha256,
        "checksum_verified": sha256 == EXPECTED_DATASET_SHA256,
        "modeling_performed": False,
        "future_predictions_generated": False,
        "target_investigation": evaluate_forecasting_targets(df),
        "time_series_preparation": evaluate_time_series_preparation(df),
        "candidate_approaches": evaluate_candidate_approaches(),
    }

    charts = generate_strategy_charts(df, outputs_dir=out)
    json_path = out / "forecasting_strategy_summary.json"
    json_path.write_text(json.dumps(strategy_summary, indent=2), encoding="utf-8")

    post_sha = compute_file_sha256(dataset_path)
    if post_sha != EXPECTED_DATASET_SHA256:
        raise RuntimeError(f"Original dataset checksum changed after strategy run: {post_sha}")

    return strategy_summary, charts, json_path


if __name__ == "__main__":
    summary, chart_paths, out_json = run_forecasting_strategy()
    print(f"Dataset verified: {summary['dataset_sha256']}")
    print(f"Saved strategy summary: {out_json}")
    for path in chart_paths:
        print(f"Saved chart: {path}")

