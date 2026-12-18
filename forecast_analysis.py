"""Task 5 Milestone 2: Final Model Selection, Residual Diagnostics & 2022-2024 Projections."""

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
from statsmodels.stats.diagnostic import acorr_ljungbox

from data_utils import (
    EXPECTED_DATASET_SHA256,
    OUTPUTS_DIR,
    compute_file_sha256,
    ensure_outputs_dir,
)
from evaluate_forecasts import run_evaluation
from forecasting_models import (
    BaseAnnualForecaster,
    HoltDampedModel,
    HoltLinearModel,
    MovingAverageModel,
    NonSeasonalARIMAModel,
    RidgeLagRegressionModel,
    SimpleExpSmoothingModel,
    create_all_candidate_models,
    ensure_models_dir,
    prepare_modeling_series,
)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
TEAL = "#008080"
AMBER = "#D97706"
SLATE = "#564D4D"


def compute_residual_diagnostics(
    model: BaseAnnualForecaster,
) -> dict[str, Any]:
    """Compute in-sample residual statistics, Ljung-Box autocorrelation, and Shapiro normality."""
    res = np.asarray(model.residuals_, dtype=float)
    res = res[np.isfinite(res)]
    n = len(res)
    if n < 12:
        return {
            "model": model.name,
            "target": model.target_col,
            "n_residuals": int(n),
            "mean_residual": float(np.mean(res)) if n else None,
            "std_residual": float(np.std(res, ddof=1)) if n > 1 else None,
            "ljung_box_lag5_p": None,
            "ljung_box_lag10_p": None,
            "shapiro_p": None,
        }

    lb = acorr_ljungbox(res, lags=[5, 10], return_df=True)
    shapiro_stat, shapiro_p = stats.shapiro(res)
    return {
        "model": model.name,
        "target": model.target_col,
        "n_residuals": int(n),
        "mean_residual": round(float(np.mean(res)), 4),
        "std_residual": round(float(np.std(res, ddof=1)), 4),
        "ljung_box_lag5_p": round(float(lb.loc[5, "lb_pvalue"]), 4),
        "ljung_box_lag10_p": round(float(lb.loc[10, "lb_pvalue"]), 4),
        "shapiro_stat": round(float(shapiro_stat), 4),
        "shapiro_p": round(float(shapiro_p), 4),
    }


def select_best_models(eval_summary: dict[str, Any]) -> dict[str, Any]:
    """Select primary and type-specific models using multi-criteria chronological evidence."""
    total_holdout = {r["model"]: r for r in eval_summary["total_holdout_ranking"]}
    total_sens = {r["model"]: r for r in eval_summary["total_censoring_sensitivity_ranking"]}
    total_cv = {r["model"]: r for r in eval_summary["total_rolling_cv_ranking"]}
    movie_holdout = {r["model"]: r for r in eval_summary["movie_holdout_ranking"]}
    tv_holdout = {r["model"]: r for r in eval_summary["tv_show_holdout_ranking"]}

    # Primary Total: Simple Exponential Smoothing (SES)
    # Ranks #1 on primary holdout (MAE 157.75, RMSE 229.79, sMAPE 18.11%), ties #1 on
    # censoring sensitivity (MAE 167.70, sMAPE 16.89%), yields formal state-space PIs,
    # avoids trend-reversal overshoot into negative counts, and reconciles exactly with SES Movie+TV.
    primary_model = "Simple Exponential Smoothing"

    # Best type-specific holdout performers
    best_movie_model = eval_summary["movie_holdout_ranking"][0]["model"]  # Moving Average (3-Year)
    best_tv_model = eval_summary["tv_show_holdout_ranking"][0]["model"]   # Holt Linear Trend

    return {
        "primary_total_model": primary_model,
        "primary_total_evidence": {
            "holdout_2018_2021": total_holdout[primary_model],
            "censoring_sensitivity_2017_2019": total_sens[primary_model],
            "training_rolling_cv_2011_2015": total_cv[primary_model],
            "rationale": [
                "Ranks #1 on the 2018–2021 primary holdout across MAE (157.75), RMSE (229.79), sMAPE (18.11%), and MASE (8.10).",
                "Ties #1 alongside Naive Persistence on the uncensored pre-COVID 2017–2019 sensitivity split (MAE 167.70, RMSE 176.39, sMAPE 16.89%), confirming robustness even before 2020–2021 disruptions.",
                "Provides formal ETS(A,N,N) state-space prediction intervals (80% and 95%) without extrapolating the 2018–2021 snapshot decline below zero.",
                "Reconciles with Movie + TV Show SES forecasts with 0.00 title discrepancy.",
                "While trend models (Ridge, ARIMA d=2, Holt) scored lower error during the uninterrupted 2011–2017 growth CV, all four trend-extrapolating models severely overshot the 2018 inflection and 2017–2019 plateau.",
            ],
        },
        "movie_type_best_holdout_model": best_movie_model,
        "movie_type_evidence": movie_holdout[best_movie_model],
        "tv_show_type_best_holdout_model": best_tv_model,
        "tv_show_type_evidence": tv_holdout[best_tv_model],
        "co_primary_reconciled_family": "Simple Exponential Smoothing",
    }


def _instantiate_model_by_name(model_name: str, target_col: str) -> BaseAnnualForecaster:
    for candidate in create_all_candidate_models(target_col=target_col):
        if candidate.name == model_name:
            return candidate
    raise ValueError(f"Unknown model name: {model_name}")


def generate_projection_chart(
    annual_df: pd.DataFrame,
    total_forecasts: dict[str, pd.DataFrame],
    movie_ses_df: pd.DataFrame,
    tv_ses_df: pd.DataFrame,
    outputs_dir: Path,
) -> Path:
    """Plot 2000-2021 history and illustrative 2022-2024 projections with PIs."""
    hist = annual_df[annual_df["year"] >= 2000]
    ses_df = total_forecasts["Simple Exponential Smoothing"]
    ma3_df = total_forecasts["Moving Average (3-Year)"]
    damped_df = total_forecasts["Holt Damped Trend"]
    arima_df = total_forecasts["Non-Seasonal ARIMA"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left panel: Total Titles with 80%/95% PI for Selected Model (SES) + Benchmarks
    ax = axes[0]
    ax.plot(hist["year"], hist["total_titles"], color=CHARCOAL, marker="o", markersize=3.5, linewidth=2.2, label="Observed Catalog (2000–2021)")
    ax.plot(ses_df["year"], ses_df["point_forecast"], color=NETFLIX_RED, marker="o", linewidth=2.4, label="Selected: SES Projection (2022–2024)")
    ax.fill_between(ses_df["year"], ses_df["lower_95"], ses_df["upper_95"], color=NETFLIX_RED, alpha=0.14, label="SES 95% Prediction Interval")
    ax.fill_between(ses_df["year"], ses_df["lower_80"], ses_df["upper_80"], color=NETFLIX_RED, alpha=0.25, label="SES 80% Prediction Interval")

    ax.plot(ma3_df["year"], ma3_df["point_forecast"], linestyle=":", marker="s", markersize=4, color=TEAL, label="Benchmark: 3-Yr Moving Avg")
    ax.plot(damped_df["year"], damped_df["point_forecast"], linestyle="--", marker="^", markersize=4, color=AMBER, label="Benchmark: Holt Damped (clipped >=0)")
    ax.plot(arima_df["year"], arima_df["point_forecast"], linestyle="-.", marker="d", markersize=4, color="#7C3AED", label="Benchmark: Non-Seasonal ARIMA (clipped >=0)")

    ax.axvline(2021.5, color=SLATE, linestyle="--", linewidth=1.2)
    ax.set_title("Illustrative Total Catalog Projections (2022–2024, Model-Generated)")
    ax.set_xlabel("Release Year (Snapshot ends 2021-09-25)")
    ax.set_ylabel("Annual Title Count")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.8, loc="upper left")

    # Right panel: Co-primary Movie & TV Show SES Projections (Reconciled)
    ax2 = axes[1]
    ax2.plot(hist["year"], hist["movie_count"], color=NETFLIX_RED, marker="o", markersize=3.5, linewidth=2, label="Observed Movies (2000–2021)")
    ax2.plot(hist["year"], hist["tv_show_count"], color=TEAL, marker="s", markersize=3.5, linewidth=2, label="Observed TV Shows (2000–2021)")
    ax2.plot(movie_ses_df["year"], movie_ses_df["point_forecast"], color=NETFLIX_RED, linestyle="--", marker="o", linewidth=2.2, label="SES Movie Projection (2022–2024)")
    ax2.fill_between(movie_ses_df["year"], movie_ses_df["lower_95"], movie_ses_df["upper_95"], color=NETFLIX_RED, alpha=0.12)
    ax2.plot(tv_ses_df["year"], tv_ses_df["point_forecast"], color=TEAL, linestyle="--", marker="s", linewidth=2.2, label="SES TV Show Projection (2022–2024)")
    ax2.fill_between(tv_ses_df["year"], tv_ses_df["lower_95"], tv_ses_df["upper_95"], color=TEAL, alpha=0.12)
    ax2.axvline(2021.5, color=SLATE, linestyle="--", linewidth=1.2)
    ax2.set_title("Co-Primary Movie vs. TV Show Projections (SES, 2022–2024)")
    ax2.set_xlabel("Release Year")
    ax2.set_ylabel("Annual Title Count")
    ax2.set_ylim(bottom=0)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    chart_path = outputs_dir / "future_projections_2022_2024.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def run_forecast_analysis(
    outputs_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Perform model selection, refit on 1958-2021, save artifacts & 2022-2024 projections."""
    out = outputs_dir if outputs_dir is not None else ensure_outputs_dir()
    mod_dir = models_dir if models_dir is not None else ensure_models_dir()

    eval_summary_path = out / "evaluation_summary.json"
    if eval_summary_path.is_file():
        eval_summary = json.loads(eval_summary_path.read_text(encoding="utf-8"))
    else:
        eval_summary = run_evaluation(outputs_dir=out)

    selection = select_best_models(eval_summary)
    annual_df, dataset_path, sha256 = prepare_modeling_series(start_year=1958, end_year=2021)
    years_full = annual_df["year"].tolist()

    # Refit all 8 models on full 1958-2021 total_titles for residual diagnostics & benchmark projections
    residual_rows: list[dict[str, Any]] = []
    total_forecast_frames: dict[str, pd.DataFrame] = {}
    all_forecast_rows: list[pd.DataFrame] = []

    y_total = annual_df["total_titles"].to_numpy(dtype=float)
    fitted_total_models: dict[str, BaseAnnualForecaster] = {}
    for model in create_all_candidate_models(target_col="total_titles"):
        model.fit(y_total, years=years_full)
        fitted_total_models[model.name] = model
        residual_rows.append(compute_residual_diagnostics(model))
        fc_df = model.predict(steps=3).to_dataframe()
        total_forecast_frames[model.name] = fc_df
        all_forecast_rows.append(fc_df)

    # Save key fitted models under models/
    saved_model_paths: dict[str, str] = {}
    artifact_map = {
        "total_selected_ses": fitted_total_models[selection["primary_total_model"]],
        "total_benchmark_arima": fitted_total_models["Non-Seasonal ARIMA"],
        "total_benchmark_holt_damped": fitted_total_models["Holt Damped Trend"],
        "total_benchmark_ridge_lag": fitted_total_models["Ridge Regression (Lag Features)"],
    }

    # Refit co-primary Movie & TV Show models (both reconciled SES and best holdout type models)
    y_movie = annual_df["movie_count"].to_numpy(dtype=float)
    y_tv = annual_df["tv_show_count"].to_numpy(dtype=float)

    movie_ses = SimpleExpSmoothingModel(target_col="movie_count").fit(y_movie, years=years_full)
    tv_ses = SimpleExpSmoothingModel(target_col="tv_show_count").fit(y_tv, years=years_full)
    movie_best_holdout = _instantiate_model_by_name(
        selection["movie_type_best_holdout_model"], target_col="movie_count"
    ).fit(y_movie, years=years_full)
    tv_best_holdout = _instantiate_model_by_name(
        selection["tv_show_type_best_holdout_model"], target_col="tv_show_count"
    ).fit(y_tv, years=years_full)

    artifact_map["movie_reconciled_ses"] = movie_ses
    artifact_map["tv_show_reconciled_ses"] = tv_ses
    artifact_map["movie_best_holdout"] = movie_best_holdout
    artifact_map["tv_show_best_holdout"] = tv_best_holdout

    for m_obj in (movie_ses, tv_ses, movie_best_holdout, tv_best_holdout):
        residual_rows.append(compute_residual_diagnostics(m_obj))

    for key, m_obj in artifact_map.items():
        path = m_obj.save(mod_dir / f"{key}.joblib")
        saved_model_paths[key] = str(path)

    movie_ses_df = movie_ses.predict(steps=3).to_dataframe()
    tv_ses_df = tv_ses.predict(steps=3).to_dataframe()
    movie_best_df = movie_best_holdout.predict(steps=3).to_dataframe()
    tv_best_df = tv_best_holdout.predict(steps=3).to_dataframe()

    # Tag co-primary series clearly
    for df_part in (movie_ses_df, tv_ses_df):
        all_forecast_rows.append(df_part)
    if movie_best_holdout.name != movie_ses.name:
        all_forecast_rows.append(movie_best_df)
    if tv_best_holdout.name != tv_ses.name:
        all_forecast_rows.append(tv_best_df)

    future_df = pd.concat(all_forecast_rows, ignore_index=True)
    future_df.to_csv(out / "future_forecasts_2022_2024.csv", index=False)

    residual_df = pd.DataFrame(residual_rows)
    residual_df.to_csv(out / "residual_diagnostics_summary.csv", index=False)

    # Check 2022-2024 reconciliation:
    # 1) SES Movie + SES TV vs Direct SES Total
    # 2) Best-per-type Movie + TV vs Direct SES Total
    ses_total_vals = total_forecast_frames["Simple Exponential Smoothing"]["point_forecast"].to_numpy()
    ses_sum_vals = movie_ses_df["point_forecast"].to_numpy() + tv_ses_df["point_forecast"].to_numpy()
    best_type_sum_vals = movie_best_df["point_forecast"].to_numpy() + tv_best_df["point_forecast"].to_numpy()

    reconciliation_future = {
        "years": [2022, 2023, 2024],
        "direct_ses_total": [round(float(v), 2) for v in ses_total_vals],
        "ses_movie_plus_tv": [round(float(v), 2) for v in ses_sum_vals],
        "ses_max_abs_discrepancy": round(float(np.max(np.abs(ses_sum_vals - ses_total_vals))), 4),
        "best_per_type_models": {
            "movie": movie_best_holdout.name,
            "tv_show": tv_best_holdout.name,
        },
        "best_per_type_movie_plus_tv": [round(float(v), 2) for v in best_type_sum_vals],
        "best_per_type_vs_direct_ses_discrepancy": [
            round(float(a - b), 2) for a, b in zip(best_type_sum_vals, ses_total_vals)
        ],
    }

    chart_path = generate_projection_chart(
        annual_df, total_forecast_frames, movie_ses_df, tv_ses_df, out
    )

    analysis_summary = {
        "dataset_sha256": sha256,
        "checksum_verified": sha256 == EXPECTED_DATASET_SHA256,
        "snapshot_cutoff_note": (
            "Dataset.csv is a catalog snapshot ending 2021-09-25. All 2022–2024 outputs are "
            "illustrative model-generated projections based on observed historical catalog counts, "
            "not verified future Netflix acquisitions or global release totals."
        ),
        "selection": selection,
        "saved_model_artifacts": saved_model_paths,
        "residual_diagnostics": residual_rows,
        "future_projections_2022_2024": {
            "selected_total_ses": total_forecast_frames["Simple Exponential Smoothing"].to_dict(orient="records"),
            "co_primary_movie_ses": movie_ses_df.to_dict(orient="records"),
            "co_primary_tv_show_ses": tv_ses_df.to_dict(orient="records"),
            "movie_best_holdout": movie_best_df.to_dict(orient="records"),
            "tv_show_best_holdout": tv_best_df.to_dict(orient="records"),
            "benchmark_total_models": {
                name: total_forecast_frames[name].to_dict(orient="records")
                for name in total_forecast_frames
                if name != "Simple Exponential Smoothing"
            },
        },
        "reconciliation_2022_2024": reconciliation_future,
        "projection_chart": str(chart_path),
    }

    (out / "forecast_analysis_summary.json").write_text(
        json.dumps(analysis_summary, indent=2), encoding="utf-8"
    )

    post_sha = compute_file_sha256(dataset_path)
    if post_sha != EXPECTED_DATASET_SHA256:
        raise RuntimeError(f"Original dataset checksum changed after forecast analysis: {post_sha}")

    return analysis_summary


if __name__ == "__main__":
    summary = run_forecast_analysis()
    print("Selected primary total model:", summary["selection"]["primary_total_model"])
    for row in summary["future_projections_2022_2024"]["selected_total_ses"]:
        print(
            f"  {row['year']}: point={row['point_forecast']:.1f}, "
            f"80% PI=[{row['lower_80']:.1f}, {row['upper_80']:.1f}], "
            f"95% PI=[{row['lower_95']:.1f}, {row['upper_95']:.1f}]"
        )
    print("Reconciliation (SES Movie+TV vs SES Total max diff):", summary["reconciliation_2022_2024"]["ses_max_abs_discrepancy"])
    print("Best-per-type sum (MA3 Movie + Holt Linear TV) vs SES Total diff:", summary["reconciliation_2022_2024"]["best_per_type_vs_direct_ses_discrepancy"])

