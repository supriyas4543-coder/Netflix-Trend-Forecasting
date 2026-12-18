"""Modular artifact loading and data helpers for the Task 5 Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_utils import (
    EXPECTED_DATASET_SHA256,
    OUTPUTS_DIR,
    TASK_DIR,
    compute_file_sha256,
    explode_multivalue_column,
    load_dataset_readonly,
    resolve_dataset_path,
)
from forecasting_models import MODELS_DIR, BaseAnnualForecaster

NAVIGATION_SECTIONS = (
    "Overview",
    "Historical Trends",
    "Model Comparison",
    "Forecast Explorer",
    "Movie vs TV Show Forecasts",
    "Methodology & Limitations",
)

SNAPSHOT_WARNING_TEXT = (
    "The dataset is a historical Netflix catalog snapshot ending September 25, 2021. "
    "Forecasts for 2022–2024 are illustrative model-generated projections and are not "
    "verified Netflix release or acquisition figures."
)

REQUIRED_ARTIFACTS = {
    "annual_series": OUTPUTS_DIR / "annual_series_1958_2021.csv",
    "holdout_comparison": OUTPUTS_DIR / "model_comparison_primary_holdout.csv",
    "rolling_cv": OUTPUTS_DIR / "rolling_origin_cv_summary.csv",
    "censoring_sensitivity": OUTPUTS_DIR / "censoring_sensitivity_comparison.csv",
    "reconciliation_check": OUTPUTS_DIR / "type_reconciliation_check.csv",
    "residual_diagnostics": OUTPUTS_DIR / "residual_diagnostics_summary.csv",
    "future_forecasts": OUTPUTS_DIR / "future_forecasts_2022_2024.csv",
    "evaluation_summary": OUTPUTS_DIR / "evaluation_summary.json",
    "forecast_analysis_summary": OUTPUTS_DIR / "forecast_analysis_summary.json",
    "selected_ses_model": MODELS_DIR / "total_selected_ses.joblib",
    "movie_ses_model": MODELS_DIR / "movie_reconciled_ses.joblib",
    "tv_ses_model": MODELS_DIR / "tv_show_reconciled_ses.joblib",
}


def inspect_required_artifacts(
    artifact_map: dict[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Check presence and readability of required Milestone 1 & 2 artifacts."""
    targets = artifact_map if artifact_map is not None else REQUIRED_ARTIFACTS
    status: dict[str, dict[str, Any]] = {}
    for key, path in targets.items():
        exists = path.is_file() and path.stat().st_size > 0
        status[key] = {
            "path": str(path),
            "exists": exists,
            "size_bytes": int(path.stat().st_size) if path.is_file() else 0,
        }
    return status


def load_json_artifact(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load a JSON artifact safely, returning (data, error_message)."""
    if not path.is_file():
        return None, f"Missing JSON artifact: {path}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"Failed to parse JSON artifact {path.name}: {exc}"


def load_csv_artifact(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Load a CSV artifact safely, returning (DataFrame, error_message)."""
    if not path.is_file():
        return None, f"Missing CSV artifact: {path}"
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return None, f"Failed to read CSV artifact {path.name}: {exc}"


def load_saved_model_readonly(path: Path) -> tuple[BaseAnnualForecaster | None, str | None]:
    """Load a persisted joblib forecaster without retraining."""
    if not path.is_file():
        return None, f"Missing saved model artifact: {path}"
    try:
        return BaseAnnualForecaster.load(path), None
    except Exception as exc:
        return None, f"Failed to load saved model {path.name}: {exc}"


def load_genre_annual_series(
    start_year: int = 1958,
    end_year: int = 2021,
    content_type: str = "All",
) -> tuple[pd.DataFrame | None, list[str], str | None]:
    """Compute annual genre counts from the read-only dataset for interactive filtering."""
    try:
        df, _, _ = load_dataset_readonly(verify_checksum=True)
    except FileNotFoundError:
        return (
            None,
            [],
            "Optional genre-level filtering is unavailable because the external Dataset.csv "
            "source file is not present in this standalone environment. Precomputed annual "
            "release, Movie/TV, model evaluation, and forecast views remain fully functional.",
        )
    except Exception as exc:
        return None, [], f"Unable to load Dataset.csv for genre breakdown: {exc}"

    subset = df[df["release_year"].between(start_year, end_year)].copy()
    if content_type in ("Movie", "TV Show"):
        subset = subset[subset["type"] == content_type]

    if subset.empty:
        return pd.DataFrame(columns=["year"]), [], None

    exploded = explode_multivalue_column(subset, column="listed_in", exclude_placeholders=True)
    top_genres = exploded["listed_in"].value_counts().index.tolist()
    grouped = (
        exploded.groupby(["release_year", "listed_in"])
        .size()
        .unstack(fill_value=0)
        .reindex(range(start_year, end_year + 1), fill_value=0)
    )
    grouped.index.name = "year"
    return grouped.reset_index(), top_genres, None


def compute_causal_rolling(series: pd.Series, window: int) -> pd.Series:
    """Compute strictly backward-looking causal rolling mean (center=False)."""
    return series.rolling(window=window, min_periods=1, center=False).mean()


def load_all_dashboard_bundle() -> dict[str, Any]:
    """Load all persisted Milestone 1/2 artifacts with graceful error reporting."""
    errors: list[str] = []
    artifact_status = inspect_required_artifacts()

    annual_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["annual_series"])
    if err:
        errors.append(err)

    holdout_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["holdout_comparison"])
    if err:
        errors.append(err)

    rolling_cv_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["rolling_cv"])
    if err:
        errors.append(err)

    sensitivity_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["censoring_sensitivity"])
    if err:
        errors.append(err)

    reconciliation_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["reconciliation_check"])
    if err:
        errors.append(err)

    residual_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["residual_diagnostics"])
    if err:
        errors.append(err)

    future_df, err = load_csv_artifact(REQUIRED_ARTIFACTS["future_forecasts"])
    if err:
        errors.append(err)

    eval_summary, err = load_json_artifact(REQUIRED_ARTIFACTS["evaluation_summary"])
    if err:
        errors.append(err)

    analysis_summary, err = load_json_artifact(REQUIRED_ARTIFACTS["forecast_analysis_summary"])
    if err:
        errors.append(err)

    selected_ses_model, err = load_saved_model_readonly(REQUIRED_ARTIFACTS["selected_ses_model"])
    if err:
        errors.append(err)

    movie_ses_model, err = load_saved_model_readonly(REQUIRED_ARTIFACTS["movie_ses_model"])
    if err:
        errors.append(err)

    tv_ses_model, err = load_saved_model_readonly(REQUIRED_ARTIFACTS["tv_ses_model"])
    if err:
        errors.append(err)

    dataset_available = False
    dataset_checksum_ok = False
    dataset_sha = None
    dataset_status = "Standalone (Dataset.csv absent)"
    try:
        dataset_path = resolve_dataset_path()
        dataset_available = True
        dataset_sha = compute_file_sha256(dataset_path)
        dataset_checksum_ok = dataset_sha == EXPECTED_DATASET_SHA256
        if dataset_checksum_ok:
            dataset_status = "Verified"
        else:
            dataset_status = "Checksum Mismatch"
            errors.append(
                f"Dataset checksum mismatch for {dataset_path.name}: "
                f"expected {EXPECTED_DATASET_SHA256}, got {dataset_sha}"
            )
    except FileNotFoundError:
        # Standalone clones exclude raw Dataset.csv; precomputed artifacts remain valid.
        pass
    except Exception as exc:
        errors.append(f"Dataset checksum check failed: {exc}")
        dataset_status = "Check Error"

    return {
        "errors": errors,
        "artifact_status": artifact_status,
        "annual_df": annual_df,
        "holdout_df": holdout_df,
        "rolling_cv_df": rolling_cv_df,
        "sensitivity_df": sensitivity_df,
        "reconciliation_df": reconciliation_df,
        "residual_df": residual_df,
        "future_df": future_df,
        "eval_summary": eval_summary,
        "analysis_summary": analysis_summary,
        "selected_ses_model": selected_ses_model,
        "movie_ses_model": movie_ses_model,
        "tv_ses_model": tv_ses_model,
        "dataset_available": dataset_available,
        "dataset_checksum_ok": dataset_checksum_ok,
        "dataset_sha": dataset_sha,
        "dataset_status": dataset_status,
    }


def extract_overview_kpis(bundle: dict[str, Any]) -> dict[str, Any]:
    """Derive Overview KPIs dynamically from persisted Milestone 2 artifacts."""
    eval_summary = bundle.get("eval_summary") or {}
    analysis_summary = bundle.get("analysis_summary") or {}
    annual_df = bundle.get("annual_df")

    window = eval_summary.get("modeling_window", [1958, 2021])
    num_obs = eval_summary.get("num_observations", len(annual_df) if annual_df is not None else 0)
    selection = analysis_summary.get("selection", {})
    selected_model = selection.get("primary_total_model", "Unavailable")
    holdout_info = selection.get("primary_total_evidence", {}).get("holdout_2018_2021", {})

    return {
        "observation_period": f"{window[0]}–{window[1]}",
        "num_observations": int(num_obs),
        "selected_model": str(selected_model),
        "holdout_mae": holdout_info.get("mae"),
        "holdout_rmse": holdout_info.get("rmse"),
        "holdout_smape": holdout_info.get("smape"),
        "holdout_mase": holdout_info.get("mase"),
    }

