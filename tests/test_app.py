"""Automated tests for Task 5 Milestone 3: Streamlit Trend Forecasting Explorer."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import app as dashboard_app  # noqa: E402
from dashboard_data import (  # noqa: E402
    NAVIGATION_SECTIONS,
    SNAPSHOT_WARNING_TEXT,
    extract_overview_kpis,
    inspect_required_artifacts,
    load_all_dashboard_bundle,
    load_csv_artifact,
    load_genre_annual_series,
    load_json_artifact,
    load_saved_model_readonly,
)
from data_utils import EXPECTED_DATASET_SHA256, compute_file_sha256, is_dataset_available, resolve_dataset_path  # noqa: E402


class TestDashboardDataAndArtifacts(unittest.TestCase):
    """Verify artifact loading, KPI extraction, graceful missing handling, and integrity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_all_dashboard_bundle()

    def test_required_artifacts_load_without_errors(self) -> None:
        self.assertEqual(self.bundle["errors"], [])
        status = inspect_required_artifacts()
        self.assertTrue(all(v["exists"] for v in status.values()), f"Missing artifacts: {status}")
        if self.bundle["dataset_available"]:
            self.assertTrue(self.bundle["dataset_checksum_ok"])
            self.assertEqual(self.bundle["dataset_sha"], EXPECTED_DATASET_SHA256)

    def test_missing_artifacts_handled_gracefully(self) -> None:
        missing_path = TASK_DIR / "outputs" / "nonexistent_file_check.json"
        data, err = load_json_artifact(missing_path)
        self.assertIsNone(data)
        self.assertIn("Missing JSON artifact", err)

        df, err_csv = load_csv_artifact(TASK_DIR / "outputs" / "nonexistent.csv")
        self.assertIsNone(df)
        self.assertIn("Missing CSV artifact", err_csv)

        model, err_mod = load_saved_model_readonly(TASK_DIR / "models" / "nonexistent.joblib")
        self.assertIsNone(model)
        self.assertIn("Missing saved model artifact", err_mod)

    def test_overview_kpis_match_persisted_results(self) -> None:
        kpis = extract_overview_kpis(self.bundle)
        self.assertEqual(kpis["observation_period"], "1958–2021")
        self.assertEqual(kpis["num_observations"], 64)
        self.assertEqual(kpis["selected_model"], "Simple Exponential Smoothing")
        self.assertAlmostEqual(float(kpis["holdout_mae"]), 157.75, places=2)
        self.assertAlmostEqual(float(kpis["holdout_rmse"]), 229.7927, places=2)
        self.assertAlmostEqual(float(kpis["holdout_smape"]), 18.1088, places=2)

    def test_model_comparison_and_reconciliation_data(self) -> None:
        holdout = self.bundle["holdout_df"]
        total_holdout = holdout[holdout["target"] == "total_titles"]
        self.assertEqual(len(total_holdout), 8)
        for col in ("mae", "rmse", "smape", "mase"):
            self.assertIn(col, total_holdout.columns)
            self.assertFalse(total_holdout[col].isna().any())

        rec = self.bundle["analysis_summary"]["reconciliation_2022_2024"]
        self.assertEqual(rec["ses_max_abs_discrepancy"], 0.0)
        self.assertEqual(rec["best_per_type_vs_direct_ses_discrepancy"], [156.14, 71.54, -13.07])

    def test_genre_series_helper_supports_filtering(self) -> None:
        gdf, top_genres, err = load_genre_annual_series(start_year=2000, end_year=2021, content_type="Movie")
        if self.bundle["dataset_available"]:
            self.assertIsNone(err)
            self.assertGreater(len(top_genres), 5)
            self.assertEqual(len(gdf), 22)
        else:
            self.assertIsNone(gdf)
            self.assertEqual(top_genres, [])
            self.assertIn("standalone environment", err)

    def test_dataset_checksum_unchanged(self) -> None:
        if not is_dataset_available():
            self.skipTest("External Dataset.csv unavailable in standalone-clone mode.")
        self.assertEqual(compute_file_sha256(resolve_dataset_path()), EXPECTED_DATASET_SHA256)


class TestStreamlitAppRendering(unittest.TestCase):
    """Verify app imports cleanly and every navigation section renders via Streamlit AppTest."""

    def test_app_module_imports(self) -> None:
        self.assertTrue(callable(dashboard_app.main))

    def test_all_navigation_sections_render_cleanly(self) -> None:
        app_path = str(TASK_DIR / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Overview raised exception: {at.exception}")
        self.assertEqual(at.title[0].value, "Netflix Trend Forecasting Explorer")

        # Verify Overview KPIs rendered
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Selected Model", metric_labels)
        self.assertIn("Holdout MAE (2018–2021)", metric_labels)

        # Navigate across every remaining section via sidebar radio
        for section in NAVIGATION_SECTIONS[1:]:
            at.sidebar.radio[0].set_value(section).run()
            self.assertFalse(at.exception, f"Section '{section}' raised exception: {at.exception}")
            header_texts = [h.value for h in at.header]
            self.assertTrue(
                any(section in h for h in header_texts),
                f"Expected header containing '{section}', got {header_texts}",
            )

            if section == "Forecast Explorer":
                labels = [m.label for m in at.metric]
                self.assertIn("2022 Projection (Model-Generated)", labels)
                self.assertIn("2023 Projection (Model-Generated)", labels)
                self.assertIn("2024 Projection (Model-Generated)", labels)

            if section == "Methodology & Limitations":
                warnings_text = " ".join(w.value for w in at.warning)
                self.assertIn(SNAPSHOT_WARNING_TEXT, warnings_text)

    def test_standalone_clone_without_dataset_renders_all_sections(self) -> None:
        """Simulate a standalone clone without Dataset.csv and verify full UI resilience."""
        st.cache_data.clear()
        with patch("dashboard_data.resolve_dataset_path", side_effect=FileNotFoundError("not present")), patch(
            "data_utils.resolve_dataset_path", side_effect=FileNotFoundError("not present")
        ):
            standalone_bundle = load_all_dashboard_bundle()
            self.assertEqual(standalone_bundle["errors"], [])
            self.assertFalse(standalone_bundle["dataset_available"])

            gdf, top_genres, genre_msg = load_genre_annual_series()
            self.assertIsNone(gdf)
            self.assertEqual(top_genres, [])
            self.assertIn("Dataset.csv", genre_msg)

            st.cache_data.clear()
            app_path = str(TASK_DIR / "app.py")
            at = AppTest.from_file(app_path, default_timeout=20)
            at.run()
            self.assertFalse(at.exception, f"Standalone Overview raised exception: {at.exception}")
            self.assertEqual(len(at.error), 0)

            for section in NAVIGATION_SECTIONS[1:]:
                at.sidebar.radio[0].set_value(section).run()
                self.assertFalse(at.exception, f"Standalone '{section}' raised exception: {at.exception}")
                self.assertEqual(len(at.error), 0, f"Unexpected st.error in '{section}': {at.error}")
                if section == "Historical Trends":
                    info_texts = " ".join(i.value for i in at.info)
                    self.assertIn("Dataset.csv", info_texts)
        st.cache_data.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)

