"""Task 5 Milestone 2: Chronological Model Evaluation, Rolling-Origin CV & Metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_utils import (
    EXPECTED_DATASET_SHA256,
    OUTPUTS_DIR,
    compute_file_sha256,
    ensure_outputs_dir,
)
from forecasting_models import (
    BaseAnnualForecaster,
    create_all_candidate_models,
    prepare_modeling_series,
)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
TEAL = "#008080"
AMBER = "#D97706"
SLATE = "#564D4D"


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (0-200 scale) with zero-safe handling."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.abs(yt) + np.abs(yp)
    num = 2.0 * np.abs(yt - yp)
    terms = np.where(denom == 0.0, 0.0, num / np.where(denom == 0.0, 1.0, denom))
    return float(100.0 * np.mean(terms))


def compute_mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
) -> float:
    """Mean Absolute Scaled Error using in-sample 1-step naive training scale."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ytr = np.asarray(y_train, dtype=float)
    if len(ytr) < 2:
        return float("nan")
    naive_diffs = np.abs(np.diff(ytr))
    scale = float(np.mean(naive_diffs))
    if scale == 0.0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)) / scale)


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, sMAPE, and MASE for a forecast evaluation window."""
    return {
        "mae": round(compute_mae(y_true, y_pred), 4),
        "rmse": round(compute_rmse(y_true, y_pred), 4),
        "smape": round(compute_smape(y_true, y_pred), 4),
        "mase": round(compute_mase(y_true, y_pred, y_train), 4),
    }


def split_chronological(
    annual_df: pd.DataFrame,
    train_end_year: int,
    test_start_year: int,
    test_end_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a strictly chronological train/test split with no overlap."""
    if not annual_df["year"].is_monotonic_increasing:
        raise ValueError("Input annual_df must be chronologically ordered.")
    if train_end_year >= test_start_year:
        raise ValueError(
            f"Leakage detected: train_end_year ({train_end_year}) >= test_start_year ({test_start_year})."
        )
    train_df = annual_df[annual_df["year"] <= train_end_year].copy().reset_index(drop=True)
    test_df = annual_df[
        annual_df["year"].between(test_start_year, test_end_year)
    ].copy().reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty train or test partition.")
    return train_df, test_df


def evaluate_models_on_split(
    annual_df: pd.DataFrame,
    target_col: str,
    train_end_year: int,
    test_start_year: int,
    test_end_year: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fit all 8 candidate models on train partition and evaluate on chronological test partition."""
    train_df, test_df = split_chronological(
        annual_df,
        train_end_year=train_end_year,
        test_start_year=test_start_year,
        test_end_year=test_end_year,
    )
    y_train = train_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)
    train_years = train_df["year"].tolist()
    test_years = test_df["year"].tolist()
    steps = len(test_df)

    rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}

    for model in create_all_candidate_models(target_col=target_col):
        model.fit(y_train, years=train_years)
        fc = model.predict(steps=steps)
        metrics = compute_forecast_metrics(y_test, fc.point_forecast, y_train)
        residuals_test = y_test - fc.point_forecast
        rows.append(
            {
                "target": target_col,
                "model": model.name,
                "train_span": f"{train_years[0]}–{train_years[-1]}",
                "test_span": f"{test_years[0]}–{test_years[-1]}",
                **metrics,
                "mean_bias": round(float(np.mean(residuals_test)), 4),
                "intervals_supported": fc.intervals_supported,
                "params_json": json.dumps(model.params_),
            }
        )
        details[model.name] = {
            "model_obj": model,
            "forecast": fc,
            "metrics": metrics,
            "test_years": test_years,
            "y_test": y_test,
            "test_residuals": residuals_test,
        }

    comparison_df = pd.DataFrame(rows).sort_values(["rmse", "mae"], kind="mergesort").reset_index(drop=True)
    return comparison_df, details


def evaluate_training_era_rolling_cv(
    annual_df: pd.DataFrame,
    target_col: str,
    train_end_limit: int = 2017,
    origins: tuple[int, ...] = (2011, 2012, 2013, 2014, 2015),
    horizon: int = 2,
) -> pd.DataFrame:
    """Run expanding-window rolling-origin CV strictly within the training era (<= 2017)."""
    for origin in origins:
        if origin + horizon > train_end_limit:
            raise ValueError(
                f"Rolling origin {origin} + horizon {horizon} exceeds training limit {train_end_limit}."
            )

    per_model_records: dict[str, list[dict[str, float]]] = {}
    for origin in origins:
        train_df, val_df = split_chronological(
            annual_df,
            train_end_year=origin,
            test_start_year=origin + 1,
            test_end_year=origin + horizon,
        )
        y_train = train_df[target_col].to_numpy(dtype=float)
        y_val = val_df[target_col].to_numpy(dtype=float)
        train_years = train_df["year"].tolist()

        for model in create_all_candidate_models(target_col=target_col):
            model.fit(y_train, years=train_years)
            fc = model.predict(steps=len(val_df))
            m = compute_forecast_metrics(y_val, fc.point_forecast, y_train)
            per_model_records.setdefault(model.name, []).append(m)

    summary_rows: list[dict[str, Any]] = []
    for model_name, metrics_list in per_model_records.items():
        summary_rows.append(
            {
                "target": target_col,
                "model": model_name,
                "origins_evaluated": len(metrics_list),
                "horizon": horizon,
                "cv_mean_mae": round(float(np.mean([r["mae"] for r in metrics_list])), 4),
                "cv_mean_rmse": round(float(np.mean([r["rmse"] for r in metrics_list])), 4),
                "cv_mean_smape": round(float(np.mean([r["smape"] for r in metrics_list])), 4),
                "cv_mean_mase": round(float(np.mean([r["mase"] for r in metrics_list])), 4),
            }
        )

    return pd.DataFrame(summary_rows).sort_values(["cv_mean_rmse", "cv_mean_mae"]).reset_index(drop=True)


def check_type_reconciliation(
    total_details: dict[str, dict[str, Any]],
    movie_details: dict[str, dict[str, Any]],
    tv_details: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Compare sum(Movie + TV Show forecasts) against independent Total forecast."""
    rows: list[dict[str, Any]] = []
    for model_name, t_info in total_details.items():
        total_fc = t_info["forecast"].point_forecast
        movie_fc = movie_details[model_name]["forecast"].point_forecast
        tv_fc = tv_details[model_name]["forecast"].point_forecast
        bottom_up_sum = movie_fc + tv_fc
        diff = bottom_up_sum - total_fc
        rows.append(
            {
                "model": model_name,
                "years": str(t_info["test_years"]),
                "max_abs_discrepancy": round(float(np.max(np.abs(diff))), 4),
                "mean_signed_discrepancy": round(float(np.mean(diff)), 4),
                "reconciles_within_1_title": bool(np.max(np.abs(diff)) <= 1.0),
                "bottom_up_forecasts": [round(float(v), 2) for v in bottom_up_sum],
                "direct_total_forecasts": [round(float(v), 2) for v in total_fc],
            }
        )
    return pd.DataFrame(rows)


def generate_evaluation_charts(
    annual_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    total_details: dict[str, dict[str, Any]],
    movie_details: dict[str, dict[str, Any]],
    tv_details: dict[str, dict[str, Any]],
    outputs_dir: Path,
) -> list[Path]:
    """Create Milestone 2 evaluation visualizations under outputs/."""
    created: list[Path] = []
    hist_recent = annual_df[annual_df["year"] >= 2005]
    train_recent = hist_recent[hist_recent["year"] <= 2017]
    test_recent = hist_recent[hist_recent["year"] >= 2018]

    # 1. Actual vs Predicted (Holdout 2018-2021)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(train_recent["year"], train_recent["total_titles"], color=CHARCOAL, linewidth=2.2, label="Actual Train (2005–2017)")
    ax.plot(test_recent["year"], test_recent["total_titles"], color=NETFLIX_RED, marker="o", linewidth=2.5, label="Actual Holdout (2018–2021)")

    highlight_models = [
        ("Naive Persistence", "--", "#1D4ED8"),
        ("Moving Average (3-Year)", ":", "#6B7280"),
        ("Simple Exponential Smoothing", "-.", TEAL),
        ("Holt Damped Trend", "--", AMBER),
        ("Non-Seasonal ARIMA", "-", "#7C3AED"),
        ("Ridge Regression (Lag Features)", ":", "#059669"),
    ]
    for m_name, ls, color in highlight_models:
        fc = total_details[m_name]["forecast"]
        ax.plot(fc.forecast_years, fc.point_forecast, linestyle=ls, marker="s", markersize=4, linewidth=1.8, color=color, label=m_name)

    ax.axvline(2017.5, color=SLATE, linestyle="--", linewidth=1.1)
    ax.set_title("Primary Holdout Evaluation: Actual vs. Predicted Annual Titles (Train 1958–2017, Test 2018–2021)")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Catalog Titles Released")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    p1 = outputs_dir / "actual_vs_predicted_holdout.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Forecast Error Comparison Chart (MAE, RMSE, sMAPE)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    ordered = primary_df.sort_values("rmse", ascending=True)
    y_pos = np.arange(len(ordered))
    axes[0].barh(y_pos, ordered["mae"], color=TEAL, alpha=0.88)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered["model"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_title("Holdout MAE (2018–2021)")
    axes[0].set_xlabel("MAE (Titles)")

    axes[1].barh(y_pos, ordered["rmse"], color=NETFLIX_RED, alpha=0.88)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(ordered))
    axes[1].invert_yaxis()
    axes[1].set_title("Holdout RMSE (2018–2021)")
    axes[1].set_xlabel("RMSE (Titles)")

    axes[2].barh(y_pos, ordered["smape"], color=AMBER, alpha=0.88)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([""] * len(ordered))
    axes[2].invert_yaxis()
    axes[2].set_title("Holdout sMAPE (%) (2018–2021)")
    axes[2].set_xlabel("sMAPE (%)")
    fig.tight_layout()
    p2 = outputs_dir / "forecast_error_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3. Forecast Residual Plots (in-sample & holdout residuals for top 4 models)
    top4_models = primary_df["model"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, m_name in zip(axes.flat, top4_models):
        info = total_details[m_name]
        model_obj: BaseAnnualForecaster = info["model_obj"]
        in_res = model_obj.residuals_
        in_years = model_obj.train_years_[-len(in_res) :]
        out_res = info["test_residuals"]
        out_years = info["test_years"]
        ax.plot(in_years, in_res, color=SLATE, linewidth=1.2, label="In-sample residuals (1958–2017)")
        ax.plot(out_years, out_res, color=NETFLIX_RED, marker="o", linewidth=1.8, label="Holdout errors (2018–2021)")
        ax.axhline(0, color=CHARCOAL, linestyle="--", linewidth=1)
        ax.set_title(f"Residuals: {m_name}")
        ax.set_xlabel("Release Year")
        ax.set_ylabel("Actual − Predicted")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p3 = outputs_dir / "forecast_residuals_diagnostics.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    # 4. Movie vs TV Show Holdout Comparison & Bottom-up Sum
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, label, col, det in [
        (axes[0], "Movie Counts (2005–2021)", "movie_count", movie_details),
        (axes[1], "TV Show Counts (2005–2021)", "tv_show_count", tv_details),
    ]:
        ax.plot(train_recent["year"], train_recent[col], color=CHARCOAL, linewidth=2, label="Actual Train")
        ax.plot(test_recent["year"], test_recent[col], color=NETFLIX_RED, marker="o", linewidth=2.4, label="Actual Holdout")
        for m_name, ls, c in [
            ("Simple Exponential Smoothing", "-.", TEAL),
            ("Moving Average (3-Year)", ":", "#6B7280"),
            ("Holt Damped Trend", "--", AMBER),
            ("Non-Seasonal ARIMA", "-", "#7C3AED"),
        ]:
            fc = det[m_name]["forecast"]
            ax.plot(fc.forecast_years, fc.point_forecast, linestyle=ls, marker="s", markersize=4, color=c, label=m_name)
        ax.axvline(2017.5, color=SLATE, linestyle="--", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("Release Year")
        ax.set_ylabel("Titles")
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    p4 = outputs_dir / "movie_tv_forecast_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4)

    return created


def run_evaluation(outputs_dir: Path | None = None) -> dict[str, Any]:
    """Run all Milestone 2 chronological evaluations and save tables, JSON, and charts."""
    out = outputs_dir if outputs_dir is not None else ensure_outputs_dir()
    annual_df, dataset_path, sha256 = prepare_modeling_series(start_year=1958, end_year=2021)
    annual_df.to_csv(out / "annual_series_1958_2021.csv", index=False)

    # 1. Primary holdout (1958-2017 -> 2018-2021) for Total, Movie, TV Show
    total_holdout_df, total_details = evaluate_models_on_split(
        annual_df, "total_titles", train_end_year=2017, test_start_year=2018, test_end_year=2021
    )
    movie_holdout_df, movie_details = evaluate_models_on_split(
        annual_df, "movie_count", train_end_year=2017, test_start_year=2018, test_end_year=2021
    )
    tv_holdout_df, tv_details = evaluate_models_on_split(
        annual_df, "tv_show_count", train_end_year=2017, test_start_year=2018, test_end_year=2021
    )

    combined_holdout = pd.concat([total_holdout_df, movie_holdout_df, tv_holdout_df], ignore_index=True)
    combined_holdout.to_csv(out / "model_comparison_primary_holdout.csv", index=False)

    # 2. Training-era rolling-origin CV (origins 2011..2015, h=2, strictly <= 2017)
    total_cv = evaluate_training_era_rolling_cv(annual_df, "total_titles")
    movie_cv = evaluate_training_era_rolling_cv(annual_df, "movie_count")
    tv_cv = evaluate_training_era_rolling_cv(annual_df, "tv_show_count")
    combined_cv = pd.concat([total_cv, movie_cv, tv_cv], ignore_index=True)
    combined_cv.to_csv(out / "rolling_origin_cv_summary.csv", index=False)

    # 3. Censoring sensitivity analysis (1958-2016 -> 2017-2019)
    total_sens, _ = evaluate_models_on_split(
        annual_df, "total_titles", train_end_year=2016, test_start_year=2017, test_end_year=2019
    )
    movie_sens, _ = evaluate_models_on_split(
        annual_df, "movie_count", train_end_year=2016, test_start_year=2017, test_end_year=2019
    )
    tv_sens, _ = evaluate_models_on_split(
        annual_df, "tv_show_count", train_end_year=2016, test_start_year=2017, test_end_year=2019
    )
    combined_sens = pd.concat([total_sens, movie_sens, tv_sens], ignore_index=True)
    combined_sens.to_csv(out / "censoring_sensitivity_comparison.csv", index=False)

    # 4. Reconciliation check (Movie + TV vs Total)
    reconciliation_df = check_type_reconciliation(total_details, movie_details, tv_details)
    reconciliation_df.to_csv(out / "type_reconciliation_check.csv", index=False)

    # 5. Charts
    charts = generate_evaluation_charts(
        annual_df, total_holdout_df, total_details, movie_details, tv_details, out
    )

    summary = {
        "dataset_sha256": sha256,
        "checksum_verified": sha256 == EXPECTED_DATASET_SHA256,
        "modeling_window": [1958, 2021],
        "num_observations": int(len(annual_df)),
        "primary_holdout_split": {"train": [1958, 2017], "test": [2018, 2021]},
        "censoring_sensitivity_split": {"train": [1958, 2016], "test": [2017, 2019]},
        "rolling_origin_cv_design": {
            "origins": [2011, 2012, 2013, 2014, 2015],
            "horizon": 2,
            "strictly_training_era": True,
        },
        "total_holdout_ranking": total_holdout_df.to_dict(orient="records"),
        "movie_holdout_ranking": movie_holdout_df.to_dict(orient="records"),
        "tv_show_holdout_ranking": tv_holdout_df.to_dict(orient="records"),
        "total_rolling_cv_ranking": total_cv.to_dict(orient="records"),
        "total_censoring_sensitivity_ranking": total_sens.to_dict(orient="records"),
        "type_reconciliation_holdout": reconciliation_df.to_dict(orient="records"),
        "charts_created": [str(p) for p in charts],
    }

    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    post_sha = compute_file_sha256(dataset_path)
    if post_sha != EXPECTED_DATASET_SHA256:
        raise RuntimeError(f"Original dataset checksum changed after evaluation: {post_sha}")

    return summary


if __name__ == "__main__":
    res = run_evaluation()
    print("Primary holdout top 3 (Total):")
    for row in res["total_holdout_ranking"][:3]:
        print(f"  {row['model']}: MAE={row['mae']}, RMSE={row['rmse']}, sMAPE={row['smape']}%, MASE={row['mase']}")
    print("Training-era rolling CV top 3 (Total):")
    for row in res["total_rolling_cv_ranking"][:3]:
        print(f"  {row['model']}: CV_MAE={row['cv_mean_mae']}, CV_RMSE={row['cv_mean_rmse']}")

