"""Unit tests for Task 5 Milestone 2: Forecasting Models, Validation & Projections."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from data_utils import (  # noqa: E402
    EXPECTED_DATASET_SHA256,
    OUTPUTS_DIR,
    compute_file_sha256,
    is_dataset_available,
)
from evaluate_forecasts import (  # noqa: E402
    compute_mae,
    compute_mase,
    compute_rmse,
    compute_smape,
    split_chronological,
)
from forecasting_models import (  # noqa: E402
    MODELS_DIR,
    BaseAnnualForecaster,
    HoltDampedModel,
    NonSeasonalARIMAModel,
    SimpleExpSmoothingModel,
    build_lag_features,
    create_all_candidate_models,
    prepare_modeling_series,
)


class TestPreparationAndLeakageControls(unittest.TestCase):
    """Validate 1958-2021 series, chronological splits, and causal feature rules."""

    @classmethod
    def setUpClass(cls) -> None:
        if is_dataset_available():
            cls.annual_df, cls.dataset_path, cls.sha256 = prepare_modeling_series(
                start_year=1958, end_year=2021
            )
        else:
            cls.annual_df = pd.read_csv(OUTPUTS_DIR / "annual_series_1958_2021.csv")
            cls.dataset_path, cls.sha256 = None, None

    def test_dataset_checksum_unchanged(self) -> None:
        if self.dataset_path is None:
            self.skipTest("External Dataset.csv unavailable in standalone-clone mode.")
        self.assertEqual(self.sha256, EXPECTED_DATASET_SHA256)
        self.assertEqual(compute_file_sha256(self.dataset_path), EXPECTED_DATASET_SHA256)

    def test_annual_series_completeness_and_ordering(self) -> None:
        self.assertEqual(len(self.annual_df), 64)
        self.assertEqual(self.annual_df["year"].tolist(), list(range(1958, 2022)))
        self.assertTrue(self.annual_df["year"].is_monotonic_increasing)
        self.assertTrue(self.annual_df["is_observed_year"].all())
        self.assertTrue(
            (
                self.annual_df["movie_count"] + self.annual_df["tv_show_count"]
                == self.annual_df["total_titles"]
            ).all()
        )

    def test_chronological_split_rejects_overlap_or_inversion(self) -> None:
        train_df, test_df = split_chronological(self.annual_df, 2017, 2018, 2021)
        self.assertEqual(len(train_df), 60)
        self.assertEqual(len(test_df), 4)
        self.assertLess(int(train_df["year"].max()), int(test_df["year"].min()))

        with self.assertRaises(ValueError):
            split_chronological(self.annual_df, 2018, 2018, 2021)
        with self.assertRaises(ValueError):
            split_chronological(self.annual_df, 2019, 2018, 2021)

    def test_no_future_leakage_in_lag_and_rolling_features(self) -> None:
        series = pd.Series(self.annual_df["total_titles"].astype(float).to_numpy())
        feats_orig = build_lag_features(series, lags=(1, 2, 3), rolling_windows=(3, 5))

        # Mutate future values at index >= 30 and verify row 30 features remain unchanged
        mutated = series.copy()
        mutated.iloc[30:] = 999999.0
        feats_mutated = build_lag_features(mutated, lags=(1, 2, 3), rolling_windows=(3, 5))

        pd.testing.assert_series_equal(feats_orig.iloc[30], feats_mutated.iloc[30])
        pd.testing.assert_frame_equal(feats_orig.iloc[:31], feats_mutated.iloc[:31])


class TestEvaluationMetricsCorrectness(unittest.TestCase):
    """Verify MAE, RMSE, zero-safe sMAPE, and MASE calculations."""

    def test_known_metric_values(self) -> None:
        y_train = np.array([10.0, 12.0, 15.0, 19.0])  # mean |diff| = (2+3+4)/3 = 3.0
        y_true = np.array([20.0, 26.0])
        y_pred = np.array([22.0, 22.0])  # errors: -2, +4

        self.assertAlmostEqual(compute_mae(y_true, y_pred), 3.0, places=6)
        self.assertAlmostEqual(compute_rmse(y_true, y_pred), np.sqrt((4.0 + 16.0) / 2.0), places=6)
        self.assertAlmostEqual(compute_mase(y_true, y_pred, y_train), 1.0, places=6)

        expected_smape = 100.0 * np.mean([2.0 * 2.0 / 42.0, 2.0 * 4.0 / 48.0])
        self.assertAlmostEqual(compute_smape(y_true, y_pred), expected_smape, places=6)

    def test_smape_zero_safe_handling(self) -> None:
        y_true = np.array([0.0, 10.0])
        y_pred = np.array([0.0, 10.0])
        self.assertEqual(compute_smape(y_true, y_pred), 0.0)


class TestModelsPersistenceAndOutputs(unittest.TestCase):
    """Verify all 8 models fit, predict non-negative chronological outputs, and persist cleanly."""

    @classmethod
    def setUpClass(cls) -> None:
        if is_dataset_available():
            cls.annual_df, _, _ = prepare_modeling_series(start_year=1958, end_year=2021)
        else:
            cls.annual_df = pd.read_csv(OUTPUTS_DIR / "annual_series_1958_2021.csv")

    def test_all_eight_models_fit_and_predict_chronologically(self) -> None:
        y_train = self.annual_df["total_titles"].to_numpy(dtype=float)
        years = self.annual_df["year"].tolist()
        models = create_all_candidate_models(target_col="total_titles")
        self.assertEqual(len(models), 8)

        for model in models:
            model.fit(y_train, years=years)
            fc = model.predict(steps=3)
            self.assertEqual(fc.forecast_years, [2022, 2023, 2024])
            self.assertEqual(len(fc.point_forecast), 3)
            self.assertTrue(np.all(fc.point_forecast >= 0.0))
            if fc.lower_95 is not None:
                self.assertTrue(np.all(fc.lower_95 >= 0.0))
                self.assertTrue(np.all(fc.upper_95 >= fc.point_forecast))

    def test_non_seasonal_arima_enforces_zero_seasonal_order(self) -> None:
        arima = NonSeasonalARIMAModel(target_col="total_titles")
        arima.fit(self.annual_df["total_titles"].to_numpy(dtype=float), years=self.annual_df["year"].tolist())
        self.assertEqual(arima.params_["seasonal_order"], [0, 0, 0, 0])

    def test_model_persistence_and_reload(self) -> None:
        y_train = self.annual_df["total_titles"].to_numpy(dtype=float)
        years = self.annual_df["year"].tolist()
        model = SimpleExpSmoothingModel(target_col="total_titles").fit(y_train, years=years)
        orig_fc = model.predict(steps=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_path = model.save(Path(tmp_dir) / "test_ses.joblib")
            loaded = BaseAnnualForecaster.load(saved_path)
            loaded_fc = loaded.predict(steps=3)

        np.testing.assert_allclose(orig_fc.point_forecast, loaded_fc.point_forecast)
        self.assertEqual(orig_fc.forecast_years, loaded_fc.forecast_years)

    def test_milestone2_reports_models_and_outputs_exist(self) -> None:
        required_files = [
            TASK_DIR / "requirements.txt",
            TASK_DIR / "forecasting_models.py",
            TASK_DIR / "evaluate_forecasts.py",
            TASK_DIR / "forecast_analysis.py",
            TASK_DIR / "FORECASTING_MODEL_Report.md",
            TASK_DIR / "FORECASTING_EVALUATION_Report.md",
            TASK_DIR / "FUTURE_FORECAST_Report.md",
            MODELS_DIR / "total_selected_ses.joblib",
            MODELS_DIR / "movie_reconciled_ses.joblib",
            MODELS_DIR / "tv_show_reconciled_ses.joblib",
            MODELS_DIR / "movie_best_holdout.joblib",
            MODELS_DIR / "tv_show_best_holdout.joblib",
            OUTPUTS_DIR / "annual_series_1958_2021.csv",
            OUTPUTS_DIR / "model_comparison_primary_holdout.csv",
            OUTPUTS_DIR / "rolling_origin_cv_summary.csv",
            OUTPUTS_DIR / "censoring_sensitivity_comparison.csv",
            OUTPUTS_DIR / "type_reconciliation_check.csv",
            OUTPUTS_DIR / "residual_diagnostics_summary.csv",
            OUTPUTS_DIR / "future_forecasts_2022_2024.csv",
            OUTPUTS_DIR / "evaluation_summary.json",
            OUTPUTS_DIR / "forecast_analysis_summary.json",
            OUTPUTS_DIR / "actual_vs_predicted_holdout.png",
            OUTPUTS_DIR / "forecast_error_comparison.png",
            OUTPUTS_DIR / "forecast_residuals_diagnostics.png",
            OUTPUTS_DIR / "movie_tv_forecast_comparison.png",
            OUTPUTS_DIR / "future_projections_2022_2024.png",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing Milestone 2 artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty Milestone 2 artifact: {path}")

        analysis = json.loads(
            (OUTPUTS_DIR / "forecast_analysis_summary.json").read_text(encoding="utf-8")
        )
        self.assertTrue(analysis["checksum_verified"])
        self.assertEqual(analysis["dataset_sha256"], EXPECTED_DATASET_SHA256)
        self.assertEqual(
            [r["year"] for r in analysis["future_projections_2022_2024"]["selected_total_ses"]],
            [2022, 2023, 2024],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

