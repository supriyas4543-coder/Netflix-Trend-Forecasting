"""Task 5 Milestone 2: Forecasting Model Implementations & Persistence.

Implements baseline, statistical (non-seasonal ETS & ARIMA), and lag-based Ridge
regression models for annual Netflix release-year counts (1958-2021).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from data_utils import (
    TASK_DIR,
    build_annual_release_series,
    load_dataset_readonly,
)

MODELS_DIR = TASK_DIR / "models"
RANDOM_SEED = 42

MODEL_ORDER = (
    "Naive Persistence",
    "Moving Average (3-Year)",
    "Moving Average (5-Year)",
    "Simple Exponential Smoothing",
    "Holt Linear Trend",
    "Holt Damped Trend",
    "Non-Seasonal ARIMA",
    "Ridge Regression (Lag Features)",
)


def ensure_models_dir() -> Path:
    """Ensure Task 5 models directory exists and return its path."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


def prepare_modeling_series(
    start_year: int = 1958,
    end_year: int = 2021,
) -> tuple[pd.DataFrame, Path, str]:
    """Load read-only Dataset.csv and build the validated 1958-2021 annual series."""
    df, dataset_path, sha256 = load_dataset_readonly(verify_checksum=True)
    annual = build_annual_release_series(
        df,
        start_year=start_year,
        end_year=end_year,
        fill_missing_years=True,
    )
    expected_years = list(range(start_year, end_year + 1))
    if annual["year"].tolist() != expected_years:
        raise ValueError("Annual series failed chronological completeness check.")
    if not annual["is_observed_year"].all():
        raise ValueError("Selected continuous modeling window contains missing years.")
    return annual, dataset_path, sha256


def build_lag_features(
    series: pd.Series,
    lags: tuple[int, ...] = (1, 2, 3),
    rolling_windows: tuple[int, ...] = (3,),
) -> pd.DataFrame:
    """Build strictly causal lag and backward-looking rolling features.

    All features at index t depend exclusively on observations <= t-1.
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    features: dict[str, pd.Series] = {}
    for lag in lags:
        if lag < 1:
            raise ValueError(f"Lag must be >= 1 to prevent leakage, got {lag}")
        features[f"lag_{lag}"] = series.shift(lag)

    shifted = series.shift(1)
    for win in rolling_windows:
        if win < 1:
            raise ValueError(f"Rolling window must be >= 1, got {win}")
        features[f"causal_roll_mean_{win}"] = shifted.rolling(
            window=win,
            min_periods=win,
            center=False,
        ).mean()

    return pd.DataFrame(features, index=series.index)


@dataclass
class ForecastOutput:
    """Standardized container for model forecasts and intervals."""

    model_name: str
    target_col: str
    forecast_years: list[int]
    point_forecast: np.ndarray
    raw_point_forecast: np.ndarray
    lower_80: np.ndarray | None = None
    upper_80: np.ndarray | None = None
    lower_95: np.ndarray | None = None
    upper_95: np.ndarray | None = None
    intervals_supported: bool = False
    interval_method: str = "None"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert forecast output into a tidy chronological DataFrame."""
        data: dict[str, Any] = {
            "year": self.forecast_years,
            "model": self.model_name,
            "target": self.target_col,
            "point_forecast": np.round(self.point_forecast, 4),
            "raw_point_forecast": np.round(self.raw_point_forecast, 4),
            "intervals_supported": self.intervals_supported,
            "interval_method": self.interval_method,
        }
        for key, arr in (
            ("lower_80", self.lower_80),
            ("upper_80", self.upper_80),
            ("lower_95", self.lower_95),
            ("upper_95", self.upper_95),
        ):
            data[key] = np.round(arr, 4) if arr is not None else np.nan
        return pd.DataFrame(data)


class BaseAnnualForecaster:
    """Common interface for annual count forecasting models."""

    name: str = "Base"

    def __init__(self, target_col: str = "total_titles", random_state: int = RANDOM_SEED) -> None:
        self.target_col = target_col
        self.random_state = random_state
        self.train_years_: list[int] = []
        self.train_values_: np.ndarray = np.array([], dtype=float)
        self.fitted_values_: np.ndarray = np.array([], dtype=float)
        self.residuals_: np.ndarray = np.array([], dtype=float)
        self.params_: dict[str, Any] = {}

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "BaseAnnualForecaster":
        raise NotImplementedError

    def predict(self, steps: int) -> ForecastOutput:
        raise NotImplementedError

    @staticmethod
    def _clip_non_negative(values: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, np.asarray(values, dtype=float))

    def _default_future_years(self, steps: int) -> list[int]:
        last_year = int(self.train_years_[-1])
        return [last_year + i for i in range(1, steps + 1)]

    @staticmethod
    def _prepare_series_inputs(
        y: pd.Series | np.ndarray,
        years: pd.Series | list[int] | None,
    ) -> tuple[list[int], np.ndarray]:
        arr = np.asarray(y, dtype=float)
        if years is None:
            if isinstance(y, pd.Series) and np.issubdtype(y.index.dtype, np.integer):
                yr_list = [int(v) for v in y.index.tolist()]
            else:
                yr_list = list(range(len(arr)))
        else:
            yr_list = [int(v) for v in list(years)]
        if yr_list != sorted(yr_list):
            raise ValueError("Training years must be strictly sorted in ascending chronological order.")
        if len(yr_list) != len(arr):
            raise ValueError("Length mismatch between y and years.")
        return yr_list, arr

    def save(self, file_path: Path) -> Path:
        """Persist fitted forecaster to disk with joblib."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, file_path)
        return file_path

    @classmethod
    def load(cls, file_path: Path) -> "BaseAnnualForecaster":
        """Load a persisted forecaster artifact from disk."""
        return joblib.load(file_path)


class NaivePersistenceModel(BaseAnnualForecaster):
    """Last-observation persistence baseline with random-walk intervals."""

    name = "Naive Persistence"

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "NaivePersistenceModel":
        yr_list, arr = self._prepare_series_inputs(y, years)
        self.train_years_ = yr_list
        self.train_values_ = arr
        fitted = np.empty_like(arr)
        fitted[0] = arr[0]
        fitted[1:] = arr[:-1]
        self.fitted_values_ = fitted
        self.residuals_ = arr[1:] - arr[:-1]
        self.sigma_ = float(np.std(self.residuals_, ddof=1)) if len(self.residuals_) > 1 else 0.0
        self.params_ = {"last_value": float(arr[-1]), "rw_sigma": round(self.sigma_, 4)}
        return self

    def predict(self, steps: int) -> ForecastOutput:
        future_years = self._default_future_years(steps)
        raw = np.full(steps, float(self.train_values_[-1]), dtype=float)
        horizons = np.arange(1, steps + 1, dtype=float)
        se = self.sigma_ * np.sqrt(horizons)
        return ForecastOutput(
            model_name=self.name,
            target_col=self.target_col,
            forecast_years=future_years,
            point_forecast=self._clip_non_negative(raw),
            raw_point_forecast=raw,
            lower_80=self._clip_non_negative(raw - 1.28155 * se),
            upper_80=self._clip_non_negative(raw + 1.28155 * se),
            lower_95=self._clip_non_negative(raw - 1.95996 * se),
            upper_95=self._clip_non_negative(raw + 1.95996 * se),
            intervals_supported=True,
            interval_method="Random-walk analytical normal intervals",
            params=self.params_,
        )


class MovingAverageModel(BaseAnnualForecaster):
    """Causal k-year simple moving average baseline."""

    def __init__(
        self,
        window: int = 3,
        target_col: str = "total_titles",
        random_state: int = RANDOM_SEED,
    ) -> None:
        super().__init__(target_col=target_col, random_state=random_state)
        if window < 2:
            raise ValueError("Moving average window must be >= 2.")
        self.window = int(window)
        self.name = f"Moving Average ({self.window}-Year)"

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "MovingAverageModel":
        yr_list, arr = self._prepare_series_inputs(y, years)
        if len(arr) < self.window:
            raise ValueError(f"Series length ({len(arr)}) must be >= window ({self.window}).")
        self.train_years_ = yr_list
        self.train_values_ = arr

        s = pd.Series(arr)
        causal_ma = s.shift(1).rolling(window=self.window, min_periods=self.window, center=False).mean()
        valid_mask = ~causal_ma.isna()
        self.fitted_values_ = causal_ma.to_numpy()
        self.residuals_ = arr[valid_mask] - self.fitted_values_[valid_mask]
        self.last_mean_ = float(np.mean(arr[-self.window :]))
        self.sigma_ = float(np.std(self.residuals_, ddof=1)) if len(self.residuals_) > 1 else 0.0
        self.params_ = {
            "window": self.window,
            "last_window_mean": round(self.last_mean_, 4),
            "residual_sigma": round(self.sigma_, 4),
        }
        return self

    def predict(self, steps: int) -> ForecastOutput:
        future_years = self._default_future_years(steps)
        raw = np.full(steps, self.last_mean_, dtype=float)
        horizons = np.arange(1, steps + 1, dtype=float)
        se = self.sigma_ * np.sqrt(horizons)
        return ForecastOutput(
            model_name=self.name,
            target_col=self.target_col,
            forecast_years=future_years,
            point_forecast=self._clip_non_negative(raw),
            raw_point_forecast=raw,
            lower_80=self._clip_non_negative(raw - 1.28155 * se),
            upper_80=self._clip_non_negative(raw + 1.28155 * se),
            lower_95=self._clip_non_negative(raw - 1.95996 * se),
            upper_95=self._clip_non_negative(raw + 1.95996 * se),
            intervals_supported=True,
            interval_method="Empirical residual normal intervals",
            params=self.params_,
        )


class ETSStateSpaceModel(BaseAnnualForecaster):
    """Non-seasonal additive ETS wrapper for SES, Holt Linear, and Holt Damped."""

    def __init__(
        self,
        name: str,
        trend: str | None,
        damped_trend: bool,
        target_col: str = "total_titles",
        random_state: int = RANDOM_SEED,
    ) -> None:
        super().__init__(target_col=target_col, random_state=random_state)
        self.name = name
        self.trend = trend
        self.damped_trend = damped_trend
        self.model_fit_: Any = None

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "ETSStateSpaceModel":
        yr_list, arr = self._prepare_series_inputs(y, years)
        self.train_years_ = yr_list
        self.train_values_ = arr
        idx = pd.period_range(start=str(yr_list[0]), periods=len(arr), freq="Y")
        y_series = pd.Series(arr, index=idx)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ets = ETSModel(
                y_series,
                error="add",
                trend=self.trend,
                damped_trend=self.damped_trend,
                seasonal=None,
            )
            fit = ets.fit(disp=False)

        self.model_fit_ = fit
        self.fitted_values_ = np.asarray(fit.fittedvalues, dtype=float)
        self.residuals_ = arr - self.fitted_values_
        self.params_ = {
            "trend": self.trend,
            "damped_trend": self.damped_trend,
            "alpha": round(float(fit.smoothing_level), 4),
            "beta": round(float(fit.smoothing_trend), 4) if self.trend is not None else None,
            "phi": round(float(fit.damping_trend), 4) if self.damped_trend else None,
            "aicc": round(float(fit.aicc), 2) if np.isfinite(fit.aicc) else None,
        }
        return self

    def predict(self, steps: int) -> ForecastOutput:
        future_years = self._default_future_years(steps)
        n = len(self.train_values_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_95 = self.model_fit_.get_prediction(start=n, end=n + steps - 1).summary_frame(alpha=0.05)
            pred_80 = self.model_fit_.get_prediction(start=n, end=n + steps - 1).summary_frame(alpha=0.20)

        raw = pred_95["mean"].to_numpy(dtype=float)
        return ForecastOutput(
            model_name=self.name,
            target_col=self.target_col,
            forecast_years=future_years,
            point_forecast=self._clip_non_negative(raw),
            raw_point_forecast=raw,
            lower_80=self._clip_non_negative(pred_80["pi_lower"].to_numpy(dtype=float)),
            upper_80=self._clip_non_negative(pred_80["pi_upper"].to_numpy(dtype=float)),
            lower_95=self._clip_non_negative(pred_95["pi_lower"].to_numpy(dtype=float)),
            upper_95=self._clip_non_negative(pred_95["pi_upper"].to_numpy(dtype=float)),
            intervals_supported=True,
            interval_method="ETS state-space prediction intervals",
            params=self.params_,
        )


class SimpleExpSmoothingModel(ETSStateSpaceModel):
    """Simple Exponential Smoothing (no trend, no seasonality)."""

    def __init__(self, target_col: str = "total_titles", random_state: int = RANDOM_SEED) -> None:
        super().__init__(
            name="Simple Exponential Smoothing",
            trend=None,
            damped_trend=False,
            target_col=target_col,
            random_state=random_state,
        )


class HoltLinearModel(ETSStateSpaceModel):
    """Holt Linear Trend Exponential Smoothing (non-seasonal)."""

    def __init__(self, target_col: str = "total_titles", random_state: int = RANDOM_SEED) -> None:
        super().__init__(
            name="Holt Linear Trend",
            trend="add",
            damped_trend=False,
            target_col=target_col,
            random_state=random_state,
        )


class HoltDampedModel(ETSStateSpaceModel):
    """Holt Damped Trend Exponential Smoothing (non-seasonal)."""

    def __init__(self, target_col: str = "total_titles", random_state: int = RANDOM_SEED) -> None:
        super().__init__(
            name="Holt Damped Trend",
            trend="add",
            damped_trend=True,
            target_col=target_col,
            random_state=random_state,
        )


class NonSeasonalARIMAModel(BaseAnnualForecaster):
    """Non-seasonal ARIMA(p, d, q) with restrained training-only order selection.

    Differencing order d in {1, 2} is chosen using training-era rolling-origin MAE
    (never touching holdout observations), and (p, q) with p+q <= 3 is chosen by AICc
    for the selected d.
    """

    name = "Non-Seasonal ARIMA"

    def __init__(
        self,
        p_values: tuple[int, ...] = (0, 1, 2),
        d_values: tuple[int, ...] = (1, 2),
        q_values: tuple[int, ...] = (0, 1, 2),
        max_pq_sum: int = 3,
        target_col: str = "total_titles",
        random_state: int = RANDOM_SEED,
    ) -> None:
        super().__init__(target_col=target_col, random_state=random_state)
        self.p_values = p_values
        self.d_values = d_values
        self.q_values = q_values
        self.max_pq_sum = max_pq_sum
        self.selected_order_: tuple[int, int, int] = (0, 1, 0)
        self.model_fit_: Any = None

    def _best_pq_for_d(self, y_series: pd.Series, d: int) -> tuple[tuple[int, int, int], Any, float]:
        best_aicc = np.inf
        best_order: tuple[int, int, int] = (0, d, 0)
        best_fit: Any = None
        for p in self.p_values:
            for q in self.q_values:
                if p + q > self.max_pq_sum:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = ARIMA(y_series, order=(p, d, q), seasonal_order=(0, 0, 0, 0)).fit()
                    aicc = float(fit.aicc)
                    if np.isfinite(aicc) and aicc < best_aicc:
                        best_aicc = aicc
                        best_order = (p, d, q)
                        best_fit = fit
                except Exception:
                    continue
        if best_fit is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best_fit = ARIMA(y_series, order=(0, d, 0), seasonal_order=(0, 0, 0, 0)).fit()
            best_order = (0, d, 0)
            best_aicc = float(best_fit.aicc) if np.isfinite(best_fit.aicc) else 0.0
        return best_order, best_fit, best_aicc

    def _select_differencing_d(self, y_series: pd.Series) -> tuple[int, dict[int, float]]:
        """Choose d using training-era rolling-origin CV MAE (strictly inside y_series)."""
        n = len(y_series)
        if len(self.d_values) == 1 or n < 15:
            return int(self.d_values[0]), {}

        # Last 5 training-era rolling origins with 2-step ahead errors inside training set
        cv_mae: dict[int, float] = {}
        start_idx = max(12, n - 6)
        for d in self.d_values:
            errs: list[float] = []
            for split_idx in range(start_idx, n - 1):
                sub = y_series.iloc[:split_idx]
                actual = y_series.iloc[split_idx : split_idx + 2].to_numpy(dtype=float)
                try:
                    _, sub_fit, _ = self._best_pq_for_d(sub, d)
                    pred = np.maximum(0.0, np.asarray(sub_fit.forecast(steps=len(actual)), dtype=float))
                    errs.extend(np.abs(actual - pred).tolist())
                except Exception:
                    continue
            if errs:
                cv_mae[int(d)] = round(float(np.mean(errs)), 4)

        if not cv_mae:
            return int(self.d_values[0]), cv_mae
        best_d = min(cv_mae, key=lambda k: cv_mae[k])
        return int(best_d), cv_mae

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "NonSeasonalARIMAModel":
        yr_list, arr = self._prepare_series_inputs(y, years)
        self.train_years_ = yr_list
        self.train_values_ = arr
        idx = pd.period_range(start=str(yr_list[0]), periods=len(arr), freq="Y")
        y_series = pd.Series(arr, index=idx)

        selected_d, d_cv_mae = self._select_differencing_d(y_series)
        order, fit, aicc = self._best_pq_for_d(y_series, selected_d)
        self.selected_order_ = order
        self.model_fit_ = fit
        self.fitted_values_ = np.asarray(fit.fittedvalues, dtype=float)
        self.residuals_ = arr - self.fitted_values_
        self.params_ = {
            "order": list(order),
            "seasonal_order": [0, 0, 0, 0],
            "aicc": round(float(aicc), 2) if np.isfinite(aicc) else None,
            "training_cv_mae_by_d": d_cv_mae,
        }
        return self

    def predict(self, steps: int) -> ForecastOutput:
        future_years = self._default_future_years(steps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf_95 = self.model_fit_.get_forecast(steps=steps).summary_frame(alpha=0.05)
            sf_80 = self.model_fit_.get_forecast(steps=steps).summary_frame(alpha=0.20)

        raw = sf_95["mean"].to_numpy(dtype=float)
        return ForecastOutput(
            model_name=self.name,
            target_col=self.target_col,
            forecast_years=future_years,
            point_forecast=self._clip_non_negative(raw),
            raw_point_forecast=raw,
            lower_80=self._clip_non_negative(sf_80["mean_ci_lower"].to_numpy(dtype=float)),
            upper_80=self._clip_non_negative(sf_80["mean_ci_upper"].to_numpy(dtype=float)),
            lower_95=self._clip_non_negative(sf_95["mean_ci_lower"].to_numpy(dtype=float)),
            upper_95=self._clip_non_negative(sf_95["mean_ci_upper"].to_numpy(dtype=float)),
            intervals_supported=True,
            interval_method="ARIMA analytical forecast intervals",
            params=self.params_,
        )


class RidgeLagRegressionModel(BaseAnnualForecaster):
    """Regularized Ridge Regression on strictly causal lags (1..3) and causal 3-yr mean."""

    name = "Ridge Regression (Lag Features)"

    def __init__(
        self,
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
        lags: tuple[int, ...] = (1, 2, 3),
        rolling_windows: tuple[int, ...] = (3,),
        target_col: str = "total_titles",
        random_state: int = RANDOM_SEED,
    ) -> None:
        super().__init__(target_col=target_col, random_state=random_state)
        self.alphas = alphas
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.pipeline_: Pipeline | None = None
        self.best_alpha_: float = 10.0
        self.feature_names_: list[str] = []

    def _build_supervised(self, arr: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
        s = pd.Series(arr, dtype=float)
        feat_df = build_lag_features(s, lags=self.lags, rolling_windows=self.rolling_windows)
        valid = feat_df.dropna().index
        return feat_df.loc[valid], s.loc[valid]

    def fit(self, y: pd.Series, years: pd.Series | list[int] | None = None) -> "RidgeLagRegressionModel":
        yr_list, arr = self._prepare_series_inputs(y, years)
        self.train_years_ = yr_list
        self.train_values_ = arr

        X, target = self._build_supervised(arr)
        self.feature_names_ = list(X.columns)

        # Tune alpha strictly inside training observations via TimeSeriesSplit
        n_splits = min(3, max(2, len(X) // 12))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        best_alpha = float(self.alphas[0])
        best_cv_mae = np.inf
        cv_scores: dict[float, float] = {}

        for alpha in self.alphas:
            fold_maes: list[float] = []
            for tr_idx, val_idx in tscv.split(X):
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("ridge", Ridge(alpha=float(alpha), random_state=self.random_state)),
                    ]
                )
                pipe.fit(X.iloc[tr_idx], target.iloc[tr_idx])
                preds = np.maximum(0.0, pipe.predict(X.iloc[val_idx]))
                fold_maes.append(float(np.mean(np.abs(target.iloc[val_idx].to_numpy() - preds))))
            mean_mae = float(np.mean(fold_maes))
            cv_scores[float(alpha)] = round(mean_mae, 4)
            if mean_mae < best_cv_mae:
                best_cv_mae = mean_mae
                best_alpha = float(alpha)

        self.best_alpha_ = best_alpha
        self.pipeline_ = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=best_alpha, random_state=self.random_state)),
            ]
        )
        self.pipeline_.fit(X, target)

        fitted_valid = self.pipeline_.predict(X)
        fitted_full = np.full_like(arr, np.nan, dtype=float)
        fitted_full[X.index.to_numpy()] = fitted_valid
        self.fitted_values_ = fitted_full
        self.residuals_ = target.to_numpy() - fitted_valid
        self.sigma_ = float(np.std(self.residuals_, ddof=1)) if len(self.residuals_) > 1 else 0.0
        self.params_ = {
            "best_alpha": best_alpha,
            "features": self.feature_names_,
            "training_rows": int(len(X)),
            "cv_mae_by_alpha": cv_scores,
            "residual_sigma": round(self.sigma_, 4),
        }
        return self

    def predict(self, steps: int) -> ForecastOutput:
        future_years = self._default_future_years(steps)
        history = list(self.train_values_.astype(float))
        raw_preds: list[float] = []

        for _ in range(steps):
            row: dict[str, float] = {}
            for lag in self.lags:
                row[f"lag_{lag}"] = history[-lag]
            for win in self.rolling_windows:
                row[f"causal_roll_mean_{win}"] = float(np.mean(history[-win:]))
            X_step = pd.DataFrame([row], columns=self.feature_names_)
            yhat = float(self.pipeline_.predict(X_step)[0])
            raw_preds.append(yhat)
            # Feed non-negative predicted count recursively for multi-step lag construction
            history.append(max(0.0, yhat))

        raw = np.asarray(raw_preds, dtype=float)
        horizons = np.arange(1, steps + 1, dtype=float)
        se = self.sigma_ * np.sqrt(horizons)
        return ForecastOutput(
            model_name=self.name,
            target_col=self.target_col,
            forecast_years=future_years,
            point_forecast=self._clip_non_negative(raw),
            raw_point_forecast=raw,
            lower_80=self._clip_non_negative(raw - 1.28155 * se),
            upper_80=self._clip_non_negative(raw + 1.28155 * se),
            lower_95=self._clip_non_negative(raw - 1.95996 * se),
            upper_95=self._clip_non_negative(raw + 1.95996 * se),
            intervals_supported=True,
            interval_method="Approximate empirical residual intervals (recursive horizon scaling)",
            params=self.params_,
        )


def create_all_candidate_models(
    target_col: str = "total_titles",
    random_state: int = RANDOM_SEED,
) -> list[BaseAnnualForecaster]:
    """Instantiate the full Milestone 2 comparison suite of 8 forecasting models."""
    return [
        NaivePersistenceModel(target_col=target_col, random_state=random_state),
        MovingAverageModel(window=3, target_col=target_col, random_state=random_state),
        MovingAverageModel(window=5, target_col=target_col, random_state=random_state),
        SimpleExpSmoothingModel(target_col=target_col, random_state=random_state),
        HoltLinearModel(target_col=target_col, random_state=random_state),
        HoltDampedModel(target_col=target_col, random_state=random_state),
        NonSeasonalARIMAModel(target_col=target_col, random_state=random_state),
        RidgeLagRegressionModel(target_col=target_col, random_state=random_state),
    ]

