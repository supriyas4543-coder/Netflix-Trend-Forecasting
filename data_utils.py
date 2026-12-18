"""Shared read-only dataset loading, checksum verification, and temporal utilities for Task 5."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd

TASK_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = TASK_DIR / "outputs"

EXPECTED_DATASET_SHA256 = "90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3"

# Known placeholder tokens that may represent missing values in string columns
PLACEHOLDER_TOKENS = ("not given", "unknown", "n/a", "na", "none", "-", "?", "")


def resolve_dataset_path() -> Path:
    """Resolve the read-only original Dataset.csv path across supported layouts."""
    candidates = [
        TASK_DIR.parents[1] / "dataset" / "Dataset.csv",  # ../../dataset/Dataset.csv from task_5 folder
        TASK_DIR.parent / "dataset" / "Dataset.csv",      # ../dataset/Dataset.csv
        TASK_DIR / "dataset" / "Dataset.csv",             # ./dataset/Dataset.csv inside standalone clone
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Original dataset not found. Searched: {searched}")


def is_dataset_available() -> bool:
    """Return True if the external Dataset.csv exists in any supported layout."""
    try:
        resolve_dataset_path()
        return True
    except FileNotFoundError:
        return False


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file to verify read-only integrity."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_integrity(
    file_path: Path | None = None,
    expected_sha256: str = EXPECTED_DATASET_SHA256,
) -> str:
    """Verify the original Dataset.csv SHA-256 checksum matches the expected digest."""
    target = file_path if file_path is not None else resolve_dataset_path()
    actual = compute_file_sha256(target)
    if actual != expected_sha256:
        raise ValueError(
            f"Dataset checksum mismatch for {target}: expected {expected_sha256}, got {actual}"
        )
    return actual


def ensure_outputs_dir() -> Path:
    """Ensure the Task 5 outputs directory exists and return its path."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def load_dataset_readonly(verify_checksum: bool = True) -> tuple[pd.DataFrame, Path, str]:
    """Load the original dataset in memory without modifying it."""
    dataset_path = resolve_dataset_path()
    sha256 = compute_file_sha256(dataset_path)
    if verify_checksum and sha256 != EXPECTED_DATASET_SHA256:
        raise ValueError(
            f"Dataset checksum mismatch for {dataset_path}: "
            f"expected {EXPECTED_DATASET_SHA256}, got {sha256}"
        )
    df = pd.read_csv(dataset_path)
    return df, dataset_path, sha256


def normalize_text_series(series: pd.Series) -> pd.Series:
    """Normalize whitespace and non-breaking spaces without mutating NaNs."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace("\xa0", " ", regex=False)
        .str.strip()
    )


def is_placeholder_series(series: pd.Series) -> pd.Series:
    """Return a boolean mask for missing or placeholder-like values in a Series."""
    is_na = series.isna()
    stripped_lower = normalize_text_series(series).str.lower()
    return is_na | stripped_lower.isin(PLACEHOLDER_TOKENS)


def parse_date_added(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with parsed date_added fields and addition lag years."""
    enriched = df.copy()
    cleaned_dates = normalize_text_series(enriched["date_added"])
    enriched["date_added_dt"] = pd.to_datetime(cleaned_dates, errors="coerce")
    enriched["date_added_year"] = enriched["date_added_dt"].dt.year.astype("Int64")
    enriched["date_added_month"] = enriched["date_added_dt"].dt.month.astype("Int64")
    enriched["addition_lag_years"] = (
        enriched["date_added_year"].astype("float") - enriched["release_year"].astype("float")
    )
    return enriched


def explode_multivalue_column(
    df: pd.DataFrame,
    column: str,
    exclude_placeholders: bool = True,
) -> pd.DataFrame:
    """Split a comma-separated column into one row per normalized token."""
    working = df.copy()
    working[column] = normalize_text_series(working[column]).str.split(",")
    exploded = working.explode(column)
    exploded[column] = normalize_text_series(exploded[column])
    if exclude_placeholders:
        exploded = exploded[~is_placeholder_series(exploded[column])]
    return exploded


def build_annual_release_series(
    df: pd.DataFrame,
    start_year: int | None = None,
    end_year: int | None = None,
    fill_missing_years: bool = True,
) -> pd.DataFrame:
    """Aggregate catalog counts by release_year in ascending chronological order.

    When fill_missing_years is True, reindexes across every calendar year in
    [start_year, end_year] and inserts zero-count rows for missing years.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "total_titles",
                "movie_count",
                "tv_show_count",
                "movie_share",
                "tv_show_share",
                "is_observed_year",
            ]
        )

    years = df["release_year"].dropna().astype(int)
    min_yr = int(years.min()) if start_year is None else int(start_year)
    max_yr = int(years.max()) if end_year is None else int(end_year)
    if min_yr > max_yr:
        raise ValueError(f"start_year ({min_yr}) cannot exceed end_year ({max_yr})")

    subset = df[df["release_year"].between(min_yr, max_yr)].copy()
    grouped = subset.groupby(["release_year", "type"]).size().unstack(fill_value=0)
    for col in ("Movie", "TV Show"):
        if col not in grouped.columns:
            grouped[col] = 0

    observed_years = set(grouped.index.astype(int).tolist())
    if fill_missing_years:
        full_index = pd.Index(range(min_yr, max_yr + 1), name="release_year")
        grouped = grouped.reindex(full_index, fill_value=0)
    else:
        grouped = grouped.sort_index()

    result = pd.DataFrame(
        {
            "year": grouped.index.astype(int),
            "movie_count": grouped["Movie"].astype(int).to_numpy(),
            "tv_show_count": grouped["TV Show"].astype(int).to_numpy(),
        }
    )
    result["total_titles"] = result["movie_count"] + result["tv_show_count"]
    total_nonzero = result["total_titles"].where(result["total_titles"] > 0)
    result["movie_share"] = (result["movie_count"] / total_nonzero).fillna(0.0)
    result["tv_show_share"] = (result["tv_show_count"] / total_nonzero).fillna(0.0)
    result["is_observed_year"] = result["year"].isin(observed_years)
    return result[
        [
            "year",
            "total_titles",
            "movie_count",
            "tv_show_count",
            "movie_share",
            "tv_show_share",
            "is_observed_year",
        ]
    ].sort_values("year", kind="mergesort").reset_index(drop=True)


def build_annual_added_series(
    df: pd.DataFrame,
    fill_missing_years: bool = True,
) -> pd.DataFrame:
    """Aggregate catalog additions by date_added year in ascending chronological order."""
    enriched = df if "date_added_year" in df.columns else parse_date_added(df)
    valid = enriched.dropna(subset=["date_added_year"]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["year", "total_added", "movie_added", "tv_show_added", "is_observed_year"]
        )

    valid["date_added_year"] = valid["date_added_year"].astype(int)
    min_yr = int(valid["date_added_year"].min())
    max_yr = int(valid["date_added_year"].max())

    grouped = valid.groupby(["date_added_year", "type"]).size().unstack(fill_value=0)
    for col in ("Movie", "TV Show"):
        if col not in grouped.columns:
            grouped[col] = 0

    observed_years = set(grouped.index.astype(int).tolist())
    if fill_missing_years:
        full_index = pd.Index(range(min_yr, max_yr + 1), name="date_added_year")
        grouped = grouped.reindex(full_index, fill_value=0)
    else:
        grouped = grouped.sort_index()

    result = pd.DataFrame(
        {
            "year": grouped.index.astype(int),
            "movie_added": grouped["Movie"].astype(int).to_numpy(),
            "tv_show_added": grouped["TV Show"].astype(int).to_numpy(),
        }
    )
    result["total_added"] = result["movie_added"] + result["tv_show_added"]
    result["is_observed_year"] = result["year"].isin(observed_years)
    return result[
        ["year", "total_added", "movie_added", "tv_show_added", "is_observed_year"]
    ].sort_values("year", kind="mergesort").reset_index(drop=True)

