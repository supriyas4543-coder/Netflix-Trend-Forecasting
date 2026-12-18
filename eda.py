"""Task 5 Milestone 1: Exploratory Data Analysis for Netflix Trend Forecasting."""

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
    build_annual_added_series,
    build_annual_release_series,
    compute_file_sha256,
    ensure_outputs_dir,
    explode_multivalue_column,
    is_placeholder_series,
    load_dataset_readonly,
    normalize_text_series,
    parse_date_added,
)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
SLATE = "#564D4D"
TEAL = "#008080"
AMBER = "#D97706"


def compute_missing_year_details(annual_df: pd.DataFrame) -> dict[str, Any]:
    """Identify missing calendar years and contiguous observed spans in annual_df."""
    years = annual_df["year"].astype(int).tolist()
    observed_mask = annual_df["is_observed_year"].astype(bool).tolist()
    missing_years = [yr for yr, obs in zip(years, observed_mask) if not obs]

    # Longest contiguous block of observed years
    best_start = best_end = None
    best_len = 0
    cur_start = None
    cur_len = 0
    for yr, obs in zip(years, observed_mask):
        if obs:
            if cur_start is None:
                cur_start = yr
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = yr
        else:
            cur_start = None
            cur_len = 0

    return {
        "calendar_span_start": int(min(years)),
        "calendar_span_end": int(max(years)),
        "total_calendar_years": len(years),
        "observed_year_count": int(sum(observed_mask)),
        "missing_year_count": len(missing_years),
        "missing_years": missing_years,
        "longest_contiguous_start": int(best_start) if best_start is not None else None,
        "longest_contiguous_end": int(best_end) if best_end is not None else None,
        "longest_contiguous_length": int(best_len),
    }


def compute_duplicate_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect exact rows, show_ids, exact titles, and normalized repeated titles."""
    normalized_title = normalize_text_series(df["title"]).str.lower()
    working = df.copy()
    working["_norm_title"] = normalized_title
    working["_norm_director"] = normalize_text_series(df["director"])
    working["_norm_country"] = normalize_text_series(df["country"])

    exact_title_mask = df.duplicated(subset=["title"], keep=False)
    norm_title_mask = working.duplicated(subset=["_norm_title"], keep=False)
    metadata_subset = ["_norm_title", "type", "release_year", "_norm_director", "_norm_country"]
    same_work_mask = working.duplicated(subset=metadata_subset, keep=False)

    repeated_groups: list[dict[str, Any]] = []
    for norm_t, grp in working[norm_title_mask].groupby("_norm_title"):
        distinct_works = int(grp.drop_duplicates(subset=["type", "release_year", "_norm_director"]).shape[0])
        repeated_groups.append(
            {
                "normalized_title": norm_t,
                "record_count": int(len(grp)),
                "distinct_works_estimate": distinct_works,
                "show_ids": grp["show_id"].tolist(),
                "titles_raw": grp["title"].tolist(),
                "types": grp["type"].tolist(),
                "release_years": [int(y) for y in grp["release_year"].tolist()],
                "dates_added": grp["date_added"].tolist(),
            }
        )

    return {
        "exact_full_row_duplicates": int(df.duplicated().sum()),
        "duplicate_show_id_count": int(df["show_id"].duplicated().sum()),
        "exact_title_duplicate_pairs": int(df.duplicated(subset=["title"]).sum()),
        "exact_title_involved_rows": int(exact_title_mask.sum()),
        "normalized_title_duplicate_pairs": int(working.duplicated(subset=["_norm_title"]).sum()),
        "normalized_title_involved_rows": int(norm_title_mask.sum()),
        "same_work_metadata_duplicate_pairs": int(working.duplicated(subset=metadata_subset).sum()),
        "same_work_metadata_involved_rows": int(same_work_mask.sum()),
        "repeated_title_groups": repeated_groups,
    }


def compute_quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Audit nulls, sentinel tokens, trailing NBSP, and temporal inconsistencies."""
    enriched = parse_date_added(df)
    column_audit: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        if df[col].dtype == object or str(df[col].dtype) in ("str", "string"):
            ph_mask = is_placeholder_series(df[col])
            not_given_count = int((normalize_text_series(df[col]).str.lower() == "not given").sum())
            nbsp_count = int(df[col].fillna("").astype(str).str.contains("\xa0", regex=False).sum())
            column_audit[col] = {
                "null_count": null_count,
                "placeholder_or_blank_count": int(ph_mask.sum()),
                "not_given_count": not_given_count,
                "nbsp_char_count": nbsp_count,
                "placeholder_pct": round(float(ph_mask.mean() * 100.0), 2),
            }
        else:
            column_audit[col] = {
                "null_count": null_count,
                "placeholder_or_blank_count": 0,
                "not_given_count": 0,
                "nbsp_char_count": 0,
                "placeholder_pct": 0.0,
            }

    negative_lag = enriched[enriched["addition_lag_years"] < 0]
    negative_lag_records = [
        {
            "show_id": str(row["show_id"]),
            "type": str(row["type"]),
            "title": str(row["title"]),
            "release_year": int(row["release_year"]),
            "date_added": str(row["date_added"]),
            "date_added_year": int(row["date_added_year"]),
            "lag_years": int(row["addition_lag_years"]),
        }
        for _, row in negative_lag.iterrows()
    ]

    return {
        "column_audit": column_audit,
        "unparsed_date_added_count": int(enriched["date_added_dt"].isna().sum()),
        "negative_lag_count": int(len(negative_lag)),
        "negative_lag_records": negative_lag_records,
        "literal_unknown_title_records": df[
            normalize_text_series(df["title"]).str.lower() == "unknown"
        ][["show_id", "type", "title", "release_year", "country"]].to_dict(orient="records"),
    }


def compute_annual_category_trends(
    df: pd.DataFrame,
    column: str,
    multivalue: bool = True,
    top_n: int = 8,
    min_year: int = 2005,
    max_year: int = 2021,
) -> tuple[pd.Series, pd.DataFrame]:
    """Compute overall counts and annual release-year cross-tab for top categories."""
    if multivalue:
        exploded = explode_multivalue_column(df, column=column, exclude_placeholders=True)
    else:
        exploded = df.copy()
        exploded[column] = normalize_text_series(exploded[column])
        exploded = exploded[~is_placeholder_series(exploded[column])]

    counts = exploded[column].value_counts()
    top_categories = counts.head(top_n).index.tolist()
    subset = exploded[
        exploded[column].isin(top_categories)
        & exploded["release_year"].between(min_year, max_year)
    ]
    annual = (
        subset.groupby(["release_year", column])
        .size()
        .unstack(fill_value=0)
        .reindex(range(min_year, max_year + 1), fill_value=0)
    )
    # Keep top_categories order
    annual = annual[[cat for cat in top_categories if cat in annual.columns]]
    return counts, annual


def compute_eda_summary(df: pd.DataFrame, dataset_path: Path, sha256: str) -> dict[str, Any]:
    """Compute the full Milestone 1 EDA summary dictionary."""
    enriched = parse_date_added(df)
    annual_release = build_annual_release_series(df, fill_missing_years=True)
    annual_added = build_annual_added_series(enriched, fill_missing_years=True)
    missing_year_info = compute_missing_year_details(annual_release)
    duplicate_info = compute_duplicate_summary(df)
    quality_info = compute_quality_summary(df)

    type_counts = df["type"].value_counts()
    peak_release_row = annual_release.loc[annual_release["total_titles"].idxmax()]
    peak_movie_row = annual_release.loc[annual_release["movie_count"].idxmax()]
    peak_tv_row = annual_release.loc[annual_release["tv_show_count"].idxmax()]
    peak_added_row = annual_added.loc[annual_added["total_added"].idxmax()]

    # Decade summary
    decades = ((df["release_year"] // 10) * 10).value_counts().sort_index()
    decade_summary = {f"{int(d)}s": int(c) for d, c in decades.items()}

    genre_counts, genre_annual = compute_annual_category_trends(
        df, "listed_in", multivalue=True, top_n=10, min_year=2005, max_year=2021
    )
    rating_counts, rating_annual = compute_annual_category_trends(
        df, "rating", multivalue=False, top_n=8, min_year=2005, max_year=2021
    )
    country_counts, country_annual = compute_annual_category_trends(
        df, "country", multivalue=True, top_n=10, min_year=2005, max_year=2021
    )

    lag_series = enriched["addition_lag_years"].dropna()
    monthly_added = (
        enriched["date_added_month"].value_counts().sort_index().to_dict()
    )

    recent_years = annual_release[annual_release["year"] >= 2010][
        ["year", "total_titles", "movie_count", "tv_show_count", "movie_share", "tv_show_share"]
    ].to_dict(orient="records")

    return {
        "dataset_metadata": {
            "path": str(dataset_path),
            "sha256": sha256,
            "expected_sha256": EXPECTED_DATASET_SHA256,
            "checksum_verified": sha256 == EXPECTED_DATASET_SHA256,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        },
        "content_type_summary": {
            "counts": {str(k): int(v) for k, v in type_counts.items()},
            "shares_pct": {
                str(k): round(float(v / len(df) * 100.0), 2) for k, v in type_counts.items()
            },
        },
        "release_year_summary": {
            "min_year": int(df["release_year"].min()),
            "max_year": int(df["release_year"].max()),
            "median_year": float(df["release_year"].median()),
            "mean_year": round(float(df["release_year"].mean()), 2),
            "q25_year": float(df["release_year"].quantile(0.25)),
            "q75_year": float(df["release_year"].quantile(0.75)),
            "titles_2000_to_2021": int((df["release_year"] >= 2000).sum()),
            "titles_2000_to_2021_pct": round(float((df["release_year"] >= 2000).mean() * 100.0), 2),
            "titles_2010_to_2021": int((df["release_year"] >= 2010).sum()),
            "titles_2010_to_2021_pct": round(float((df["release_year"] >= 2010).mean() * 100.0), 2),
            "peak_total_year": int(peak_release_row["year"]),
            "peak_total_count": int(peak_release_row["total_titles"]),
            "peak_movie_year": int(peak_movie_row["year"]),
            "peak_movie_count": int(peak_movie_row["movie_count"]),
            "peak_tv_year": int(peak_tv_row["year"]),
            "peak_tv_count": int(peak_tv_row["tv_show_count"]),
            "decade_counts": decade_summary,
            "missing_year_analysis": missing_year_info,
            "recent_annual_counts_2010_2021": recent_years,
        },
        "date_added_summary": {
            "min_date": str(enriched["date_added_dt"].min().date()),
            "max_date": str(enriched["date_added_dt"].max().date()),
            "partial_2021_cutoff": str(enriched["date_added_dt"].max().date()),
            "peak_added_year": int(peak_added_row["year"]),
            "peak_added_count": int(peak_added_row["total_added"]),
            "annual_added_series": annual_added.to_dict(orient="records"),
            "monthly_added_totals": {int(k): int(v) for k, v in monthly_added.items()},
            "addition_lag_years_stats": {
                "mean": round(float(lag_series.mean()), 2),
                "std": round(float(lag_series.std()), 2),
                "min": int(lag_series.min()),
                "q25": float(lag_series.quantile(0.25)),
                "median": float(lag_series.median()),
                "q75": float(lag_series.quantile(0.75)),
                "max": int(lag_series.max()),
                "same_year_pct": round(float((lag_series == 0).mean() * 100.0), 2),
            },
        },
        "genre_summary": {
            "unique_genre_count": int(len(genre_counts)),
            "top_15_genres": {str(k): int(v) for k, v in genre_counts.head(15).items()},
            "top_genres_2021_counts": {str(col): int(genre_annual.loc[2021, col]) for col in genre_annual.columns},
        },
        "rating_summary": {
            "unique_rating_count": int(len(rating_counts)),
            "rating_counts": {str(k): int(v) for k, v in rating_counts.items()},
            "top_ratings_2021_counts": {str(col): int(rating_annual.loc[2021, col]) for col in rating_annual.columns},
        },
        "country_summary": {
            "unique_country_tokens_excluding_not_given": int(len(country_counts)),
            "raw_country_string_nunique": int(df["country"].nunique()),
            "top_15_countries_split": {str(k): int(v) for k, v in country_counts.head(15).items()},
            "top_countries_2021_counts": {str(col): int(country_annual.loc[2021, col]) for col in country_annual.columns},
        },
        "data_quality": quality_info,
        "duplicates_and_repeated_titles": duplicate_info,
    }


def generate_eda_charts(df: pd.DataFrame, outputs_dir: Path | None = None) -> list[Path]:
    """Generate all required EDA visualizations under outputs/ and return their paths."""
    out = outputs_dir if outputs_dir is not None else ensure_outputs_dir()
    enriched = parse_date_added(df)
    annual_release = build_annual_release_series(df, fill_missing_years=True)
    annual_added = build_annual_added_series(enriched, fill_missing_years=True)
    created: list[Path] = []

    # 1. Annual release trend (full 1925-2021 + zoomed 2000-2021)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(annual_release["year"], annual_release["total_titles"], color=NETFLIX_RED, linewidth=2)
    axes[0].fill_between(annual_release["year"], annual_release["total_titles"], color=NETFLIX_RED, alpha=0.12)
    axes[0].axvline(1958, color=TEAL, linestyle="--", linewidth=1.2, label="Continuous era starts (1958)")
    axes[0].axvline(2018, color=CHARCOAL, linestyle=":", linewidth=1.2, label="Peak year (2018: 1,146)")
    axes[0].set_title("Annual Catalog Titles by Release Year (1925–2021)")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Number of Titles")
    axes[0].legend(fontsize=8)

    recent = annual_release[annual_release["year"] >= 2000]
    axes[1].bar(recent["year"], recent["total_titles"], color=NETFLIX_RED, alpha=0.85)
    axes[1].axvline(2018, color=CHARCOAL, linestyle=":", linewidth=1.3)
    axes[1].annotate(
        "Peak: 1,146\n(2018)",
        xy=(2018, 1146),
        xytext=(2012.5, 1080),
        arrowprops={"arrowstyle": "->", "color": CHARCOAL},
        fontsize=9,
    )
    axes[1].annotate(
        "2021 snapshot\nends Sep 25 (592)",
        xy=(2021, 592),
        xytext=(2015.2, 680),
        arrowprops={"arrowstyle": "->", "color": AMBER},
        fontsize=8.5,
    )
    axes[1].set_title("Modern Era Annual Release Counts (2000–2021)")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Number of Titles")
    fig.tight_layout()
    p1 = out / "annual_release_trend.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Movie vs TV Show release trends
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    recent_m = annual_release[annual_release["year"] >= 1995]
    axes[0].plot(recent_m["year"], recent_m["movie_count"], marker="o", markersize=3.5, color=NETFLIX_RED, label="Movie")
    axes[0].plot(recent_m["year"], recent_m["tv_show_count"], marker="s", markersize=3.5, color=TEAL, label="TV Show")
    axes[0].set_title("Movie vs TV Show Annual Releases (1995–2021)")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Titles Released")
    axes[0].legend()

    share_df = annual_release[annual_release["year"] >= 2000]
    axes[1].stackplot(
        share_df["year"],
        share_df["movie_share"] * 100.0,
        share_df["tv_show_share"] * 100.0,
        labels=["Movie Share (%)", "TV Show Share (%)"],
        colors=[NETFLIX_RED, TEAL],
        alpha=0.8,
    )
    axes[1].axhline(50, color="white", linestyle="--", linewidth=1)
    axes[1].set_title("Movie vs TV Show Share by Release Year (2000–2021)")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Share of Annual Releases (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    p2 = out / "movie_vs_tv_release_trends.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3. Genre-wise trend charts
    genre_counts, genre_annual = compute_annual_category_trends(
        df, "listed_in", multivalue=True, top_n=12, min_year=2005, max_year=2021
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    top12_g = genre_counts.head(12).sort_values()
    axes[0].barh(top12_g.index, top12_g.values, color=NETFLIX_RED, alpha=0.85)
    axes[0].set_title("Top 12 Genres by Title Mentions (Multi-Label)")
    axes[0].set_xlabel("Title Count")

    for col in genre_annual.columns[:6]:
        axes[1].plot(genre_annual.index, genre_annual[col], marker="o", markersize=3, label=col)
    axes[1].set_title("Annual Release Trends for Top 6 Genres (2005–2021)")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Titles Released")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p3 = out / "genre_release_trends.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    # 4. Rating-wise release trends
    rating_counts, rating_annual = compute_annual_category_trends(
        df, "rating", multivalue=False, top_n=6, min_year=2005, max_year=2021
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    all_ratings = rating_counts.sort_values()
    axes[0].barh(all_ratings.index, all_ratings.values, color=CHARCOAL, alpha=0.85)
    axes[0].set_title("Catalog Distribution by Content Rating")
    axes[0].set_xlabel("Number of Titles")

    for col in rating_annual.columns:
        axes[1].plot(rating_annual.index, rating_annual[col], marker="o", markersize=3, label=col)
    axes[1].set_title("Annual Release Trends for Top 6 Ratings (2005–2021)")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Titles Released")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p4 = out / "rating_release_trends.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4)

    # 5. Country-wise trend charts
    country_counts, country_annual = compute_annual_category_trends(
        df, "country", multivalue=True, top_n=12, min_year=2005, max_year=2021
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    top12_c = country_counts.head(12).sort_values()
    axes[0].barh(top12_c.index, top12_c.values, color=TEAL, alpha=0.85)
    axes[0].set_title("Top 12 Production Countries (Split Credits, Excl. 'Not Given')")
    axes[0].set_xlabel("Title Credits")

    for col in country_annual.columns[:6]:
        axes[1].plot(country_annual.index, country_annual[col], marker="o", markersize=3, label=col)
    axes[1].set_title("Annual Release Trends for Top 6 Countries (2005–2021)")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Title Credits")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p5 = out / "country_release_trends.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    created.append(p5)

    # 6. Release-year distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["release_year"], bins=35, color=NETFLIX_RED, edgecolor="white", alpha=0.85)
    axes[0].axvline(df["release_year"].median(), color=CHARCOAL, linestyle="--", label=f"Median ({int(df['release_year'].median())})")
    axes[0].axvline(df["release_year"].mean(), color=TEAL, linestyle=":", label=f"Mean ({df['release_year'].mean():.1f})")
    axes[0].set_title("Release Year Histogram (All 8,790 Titles)")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    decades = ((df["release_year"] // 10) * 10).value_counts().sort_index()
    axes[1].bar([f"{int(d)}s" for d in decades.index], decades.values, color=SLATE, alpha=0.9)
    axes[1].set_title("Catalog Titles by Release Decade")
    axes[1].set_xlabel("Decade")
    axes[1].set_ylabel("Number of Titles")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p6 = out / "release_year_distribution.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    created.append(p6)

    # 7. Date-added trend and release_year lag relationship
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    rel_2008 = annual_release[annual_release["year"] >= 2008]
    axes[0].plot(annual_added["year"], annual_added["total_added"], marker="o", color=TEAL, linewidth=2, label="Added to Netflix (date_added)")
    axes[0].plot(rel_2008["year"], rel_2008["total_titles"], marker="s", color=NETFLIX_RED, linewidth=2, label="Original Releases (release_year)")
    axes[0].annotate("2021 partial\n(through Sep 25)", xy=(2021, 1498), xytext=(2017.2, 1650),
                     arrowprops={"arrowstyle": "->", "color": AMBER}, fontsize=8.5)
    axes[0].set_title("Catalog Additions vs Original Release Year (2008–2021)")
    axes[0].set_xlabel("Calendar Year")
    axes[0].set_ylabel("Number of Titles")
    axes[0].legend(fontsize=8.5)

    lag_clipped = enriched["addition_lag_years"].clip(lower=-5, upper=30)
    axes[1].hist(lag_clipped, bins=36, color=AMBER, edgecolor="white", alpha=0.85)
    axes[1].axvline(enriched["addition_lag_years"].median(), color=CHARCOAL, linestyle="--",
                    label=f"Median lag: {enriched['addition_lag_years'].median():.0f} yr")
    axes[1].set_title("Addition Lag Distribution (date_added_year − release_year, clipped at 30)")
    axes[1].set_xlabel("Lag (Years)")
    axes[1].set_ylabel("Number of Titles")
    axes[1].legend()
    fig.tight_layout()
    p7 = out / "date_added_trend_and_lag.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    created.append(p7)

    # 8. Missing-year and data quality analysis
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5), gridspec_kw={"height_ratios": [1.1, 1.3]})
    obs_vals = annual_release["is_observed_year"].astype(int).to_numpy()
    colors = [TEAL if v == 1 else NETFLIX_RED for v in obs_vals]
    axes[0].bar(annual_release["year"], np.ones_like(obs_vals), color=colors, width=0.9)
    axes[0].axvline(1958, color=CHARCOAL, linestyle="--", linewidth=1.2)
    axes[0].set_yticks([])
    axes[0].set_xlim(1924, 2022)
    axes[0].set_title("Calendar-Year Coverage (1925–2021): Teal = Observed (74 yrs), Red = Missing / Zero-Count (23 yrs)")
    axes[0].set_xlabel("Release Year (Continuous 1958–2021 Block = 64 Years)")

    quality_labels = [
        "director == 'Not Given'",
        "country == 'Not Given'",
        "date_added_year < release_year",
        "Norm-title duplicate rows",
        "Exact-title duplicate rows",
        "True NaN cells (any col)",
    ]
    dup_info = compute_duplicate_summary(df)
    q_info = compute_quality_summary(df)
    quality_counts = [
        q_info["column_audit"]["director"]["not_given_count"],
        q_info["column_audit"]["country"]["not_given_count"],
        q_info["negative_lag_count"],
        dup_info["normalized_title_involved_rows"],
        dup_info["exact_title_involved_rows"],
        int(df.isna().sum().sum()),
    ]
    axes[1].barh(quality_labels[::-1], quality_counts[::-1], color=SLATE, alpha=0.9)
    for idx, val in enumerate(quality_counts[::-1]):
        axes[1].text(val + 25, idx, f"{val}", va="center", fontsize=9)
    axes[1].set_title("Data-Quality Findings Summary (Counts across 8,790 Records)")
    axes[1].set_xlabel("Record Count")
    axes[1].set_xlim(0, max(quality_counts) * 1.12)
    fig.tight_layout()
    p8 = out / "missing_year_and_quality_analysis.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    created.append(p8)

    return created


def run_eda(outputs_dir: Path | None = None) -> tuple[dict[str, Any], list[Path], Path]:
    """Execute Milestone 1 EDA, save eda_summary.json and charts, and return artifacts."""
    out = outputs_dir if outputs_dir is not None else ensure_outputs_dir()
    df, dataset_path, sha256 = load_dataset_readonly(verify_checksum=True)
    summary = compute_eda_summary(df, dataset_path, sha256)
    charts = generate_eda_charts(df, outputs_dir=out)

    summary_path = out / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Verify original dataset remained unchanged after EDA
    post_sha = compute_file_sha256(dataset_path)
    if post_sha != EXPECTED_DATASET_SHA256:
        raise RuntimeError(f"Original dataset checksum changed after EDA: {post_sha}")

    return summary, charts, summary_path


if __name__ == "__main__":
    summary_data, chart_paths, json_path = run_eda()
    print(f"Dataset verified: {summary_data['dataset_metadata']['sha256']}")
    print(f"Saved EDA summary: {json_path}")
    for path in chart_paths:
        print(f"Saved chart: {path}")

