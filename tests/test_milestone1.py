"""Unit tests for Task 5 Milestone 1: Netflix Trend Forecasting EDA & Strategy."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from data_utils import (  # noqa: E402
    EXPECTED_DATASET_SHA256,
    OUTPUTS_DIR,
    build_annual_added_series,
    build_annual_release_series,
    compute_file_sha256,
    is_dataset_available,
    is_placeholder_series,
    load_dataset_readonly,
    parse_date_added,
)
from eda import compute_eda_summary  # noqa: E402
from forecasting_strategy import (  # noqa: E402
    evaluate_candidate_approaches,
    evaluate_forecasting_targets,
    evaluate_time_series_preparation,
)


class TestDatasetIntegrityAndSchema(unittest.TestCase):
    """Verify original dataset integrity, schema, and placeholder checks."""

    @classmethod
    def setUpClass(cls) -> None:
        if not is_dataset_available():
            raise unittest.SkipTest("External Dataset.csv unavailable in standalone-clone mode.")
        cls.df, cls.dataset_path, cls.sha256 = load_dataset_readonly(verify_checksum=True)

    def test_dataset_sha256_unchanged(self) -> None:
        self.assertEqual(self.sha256, EXPECTED_DATASET_SHA256)
        self.assertEqual(compute_file_sha256(self.dataset_path), EXPECTED_DATASET_SHA256)

    def test_dataset_dimensions_and_columns(self) -> None:
        self.assertEqual(self.df.shape, (8790, 10))
        expected_columns = [
            "show_id",
            "type",
            "title",
            "director",
            "country",
            "date_added",
            "release_year",
            "rating",
            "duration",
            "listed_in",
        ]
        self.assertEqual(list(self.df.columns), expected_columns)
        self.assertEqual(int(self.df["release_year"].min()), 1925)
        self.assertEqual(int(self.df["release_year"].max()), 2021)

    def test_placeholder_detection(self) -> None:
        self.assertEqual(int(is_placeholder_series(self.df["director"]).sum()), 2588)
        self.assertEqual(int(is_placeholder_series(self.df["country"]).sum()), 287)


class TestAnnualAggregationAndChronology(unittest.TestCase):
    """Validate annual aggregation, chronological order, missing years, and type splits."""

    @classmethod
    def setUpClass(cls) -> None:
        if not is_dataset_available():
            raise unittest.SkipTest("External Dataset.csv unavailable in standalone-clone mode.")
        cls.df, _, _ = load_dataset_readonly(verify_checksum=True)
        cls.annual_full = build_annual_release_series(cls.df, fill_missing_years=True)
        cls.annual_observed = build_annual_release_series(cls.df, fill_missing_years=False)

    def test_chronological_ordering(self) -> None:
        years = self.annual_full["year"].tolist()
        self.assertEqual(years, sorted(years))
        self.assertTrue(self.annual_full["year"].is_monotonic_increasing)
        self.assertTrue(self.annual_full["year"].is_unique)
        self.assertEqual(years, list(range(1925, 2022)))

    def test_missing_year_handling_inserts_zero_counts(self) -> None:
        self.assertEqual(len(self.annual_full), 97)
        self.assertEqual(len(self.annual_observed), 74)
        missing_rows = self.annual_full[~self.annual_full["is_observed_year"]]
        self.assertEqual(len(missing_rows), 23)
        self.assertTrue((missing_rows["total_titles"] == 0).all())
        self.assertTrue((missing_rows["movie_count"] == 0).all())
        self.assertTrue((missing_rows["tv_show_count"] == 0).all())

        # Verify 1958-2021 has zero missing years
        cont = self.annual_full[self.annual_full["year"] >= 1958]
        self.assertEqual(len(cont), 64)
        self.assertTrue(cont["is_observed_year"].all())

    def test_movie_and_tv_show_aggregation(self) -> None:
        self.assertEqual(int(self.annual_full["total_titles"].sum()), 8790)
        self.assertEqual(int(self.annual_full["movie_count"].sum()), 6126)
        self.assertEqual(int(self.annual_full["tv_show_count"].sum()), 2664)
        self.assertTrue(
            (
                self.annual_full["movie_count"] + self.annual_full["tv_show_count"]
                == self.annual_full["total_titles"]
            ).all()
        )
        # Verify 2018 peak and 2021 TV Show crossover
        row_2018 = self.annual_full.loc[self.annual_full["year"] == 2018].iloc[0]
        self.assertEqual(int(row_2018["total_titles"]), 1146)
        self.assertEqual(int(row_2018["movie_count"]), 767)
        self.assertEqual(int(row_2018["tv_show_count"]), 379)

        row_2021 = self.annual_full.loc[self.annual_full["year"] == 2021].iloc[0]
        self.assertEqual(int(row_2021["total_titles"]), 592)
        self.assertEqual(int(row_2021["movie_count"]), 277)
        self.assertEqual(int(row_2021["tv_show_count"]), 315)

    def test_date_added_aggregation_separated_and_ordered(self) -> None:
        enriched = parse_date_added(self.df)
        self.assertEqual(int(enriched["date_added_dt"].isna().sum()), 0)
        added_series = build_annual_added_series(enriched, fill_missing_years=True)
        self.assertTrue(added_series["year"].is_monotonic_increasing)
        self.assertEqual(int(added_series["year"].min()), 2008)
        self.assertEqual(int(added_series["year"].max()), 2021)
        self.assertEqual(int(added_series["total_added"].sum()), 8790)


class TestStrategyAndGeneratedArtifacts(unittest.TestCase):
    """Verify strategy diagnostics, generated JSON summaries, charts, and reports."""

    @classmethod
    def setUpClass(cls) -> None:
        if is_dataset_available():
            cls.df, cls.dataset_path, cls.sha256 = load_dataset_readonly(verify_checksum=True)
        else:
            cls.df, cls.dataset_path, cls.sha256 = None, None, None

    def test_strategy_diagnostics_do_not_allow_random_split_or_seasonality(self) -> None:
        if self.df is None:
            self.skipTest("External Dataset.csv unavailable in standalone-clone mode.")
        targets = evaluate_forecasting_targets(self.df)
        self.assertIn("Target A", targets["recommended_primary_target"]["target_id"])

        prep = evaluate_time_series_preparation(self.df)
        self.assertFalse(prep["trend_and_seasonality"]["annual_seasonality_sufficient"])
        self.assertFalse(prep["chronological_validation_and_horizons"]["random_split_allowed"])

        approaches = evaluate_candidate_approaches()
        self.assertGreaterEqual(len(approaches), 6)

    def test_reports_json_and_charts_exist(self) -> None:
        required_files = [
            TASK_DIR / "data_utils.py",
            TASK_DIR / "eda.py",
            TASK_DIR / "forecasting_strategy.py",
            TASK_DIR / "EDA_Report.md",
            TASK_DIR / "FORECASTING_STRATEGY_Report.md",
            OUTPUTS_DIR / "eda_summary.json",
            OUTPUTS_DIR / "forecasting_strategy_summary.json",
            OUTPUTS_DIR / "annual_release_trend.png",
            OUTPUTS_DIR / "movie_vs_tv_release_trends.png",
            OUTPUTS_DIR / "genre_release_trends.png",
            OUTPUTS_DIR / "rating_release_trends.png",
            OUTPUTS_DIR / "country_release_trends.png",
            OUTPUTS_DIR / "release_year_distribution.png",
            OUTPUTS_DIR / "date_added_trend_and_lag.png",
            OUTPUTS_DIR / "missing_year_and_quality_analysis.png",
            OUTPUTS_DIR / "target_comparison_overview.png",
            OUTPUTS_DIR / "time_series_diagnostics.png",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing expected artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {path}")

        eda_json = json.loads((OUTPUTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(eda_json["dataset_metadata"]["checksum_verified"])
        self.assertEqual(eda_json["dataset_metadata"]["sha256"], EXPECTED_DATASET_SHA256)

        strat_json = json.loads(
            (OUTPUTS_DIR / "forecasting_strategy_summary.json").read_text(encoding="utf-8")
        )
        self.assertFalse(strat_json["modeling_performed"])
        self.assertFalse(strat_json["future_predictions_generated"])

        # Sanity-check live EDA computation matches persisted JSON rows when Dataset.csv exists
        if self.df is not None:
            live_summary = compute_eda_summary(self.df, self.dataset_path, self.sha256)
            self.assertEqual(
                live_summary["release_year_summary"]["peak_total_count"],
                eda_json["release_year_summary"]["peak_total_count"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

