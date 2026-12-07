"""Causal, leakage-free feature engineering for daily bike sharing forecasting."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)

_EXPECTED_FORECAST_COLUMNS: tuple[str, ...] = (
    "forecast_temp",
    "forecast_hum",
    "forecast_windspeed",
    "forecast_weathersit",
)


def build_causal_features(
    df: pd.DataFrame,
    config: AppConfig | None = None,
    weather_forecast: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct strictly causal predictor features available at forecast origin ``t``.

    Drops identifier and target-component leakage columns (``instant``, ``casual``,
    ``registered``) immediately, avoids using future target-day actual weather,
    and ensures every lag and rolling statistic uses observations up to and
    including ``t`` only.

    Args:
        df: Chronologically ordered dataset containing ``dteday`` and ``cnt``.
        config: Optional ``AppConfig`` instance. Loads default config if omitted.
        weather_forecast: Optional DataFrame supplying exogenous weather forecast
            inputs (``forecast_temp``, ``forecast_hum``, ``forecast_windspeed``,
            ``forecast_weathersit``) for operational inference. Defaults to ``None``
            for leakage-free offline benchmark experiments.

    Returns:
        Tuple ``(feature_df, feature_metadata)`` where ``feature_df`` holds only
        predictor columns aligned to ``0..N-1`` and ``feature_metadata`` documents
        feature groups, excluded columns, and ``first_valid_feature_index``.

    Raises:
        ValueError: If required columns are missing, dates are not monotonic
            increasing, or ``weather_forecast`` fails schema alignment.
    """
    cfg = config or load_config()
    date_col = cfg.dataset.date_column
    target_col = cfg.dataset.target_column

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(
            f"Input DataFrame must contain date column {date_col!r} and target {target_col!r}."
        )

    work_df = df.copy().reset_index(drop=True)
    work_df[date_col] = pd.to_datetime(work_df[date_col], errors="raise")
    if not work_df[date_col].is_monotonic_increasing:
        raise ValueError(
            "Input DataFrame must be sorted in ascending chronological order before feature engineering."
        )

    # Immediately drop identifier and leakage columns from working copy
    cols_to_drop = [c for c in cfg.dataset.excluded_columns if c in work_df.columns]
    if cols_to_drop:
        work_df = work_df.drop(columns=cols_to_drop)

    dates = work_df[date_col]
    cnt_series = work_df[target_col].astype(float)

    features = pd.DataFrame(index=work_df.index)

    # 1. Calendar features observed/known at forecast origin t
    calendar_cols = ["yr", "holiday", "workingday", "season", "weathersit"]
    for col in calendar_cols:
        features[col] = work_df[col].astype(float)

    # 2. Cyclical calendar encodings at origin t
    mnth_vals = work_df["mnth"].astype(float)
    weekday_vals = work_df["weekday"].astype(float)
    features["mnth_sin"] = np.sin(2.0 * np.pi * mnth_vals / 12.0)
    features["mnth_cos"] = np.cos(2.0 * np.pi * mnth_vals / 12.0)
    features["weekday_sin"] = np.sin(2.0 * np.pi * weekday_vals / 7.0)
    features["weekday_cos"] = np.cos(2.0 * np.pi * weekday_vals / 7.0)

    # 3. Deterministic known-in-advance calendar attributes for t + 1
    # Derived strictly from timestamp (dteday[t] + 1 day), never reading df.iloc[t + 1]
    next_dates = dates + pd.Timedelta(days=1)
    next_mnth = next_dates.dt.month.astype(float)
    next_uci_weekday = ((next_dates.dt.dayofweek + 1) % 7).astype(float)
    features["next_day_mnth_sin"] = np.sin(2.0 * np.pi * next_mnth / 12.0)
    features["next_day_mnth_cos"] = np.cos(2.0 * np.pi * next_mnth / 12.0)
    features["next_day_weekday_sin"] = np.sin(2.0 * np.pi * next_uci_weekday / 7.0)
    features["next_day_weekday_cos"] = np.cos(2.0 * np.pi * next_uci_weekday / 7.0)
    features["next_day_is_weekend"] = next_dates.dt.dayofweek.isin([5, 6]).astype(float)

    # 4. Historical weather observed at origin t (<= t, never future target-day weather)
    weather_cols = ["temp", "atemp", "hum", "windspeed"]
    for col in weather_cols:
        features[col] = work_df[col].astype(float)

    zero_hum_masked_count = 0
    if cfg.preprocessing.treat_zero_humidity_as_missing:
        zero_hum_mask = features["hum"] == 0.0
        zero_hum_masked_count = int(zero_hum_mask.sum())
        if zero_hum_masked_count > 0:
            features.loc[zero_hum_mask, "hum"] = np.nan

    # 5. Strictly causal target history features (<= t)
    lag_feature_names: list[str] = []
    for lag in cfg.preprocessing.lag_features:
        if lag < 0:
            raise ValueError(f"Lag must be non-negative to prevent future leakage, got {lag}.")
        col_name = "cnt_origin" if lag == 0 else f"cnt_lag_{lag}"
        features[col_name] = cnt_series if lag == 0 else cnt_series.shift(lag)
        lag_feature_names.append(col_name)

    rolling_feature_names: list[str] = []
    for window in cfg.preprocessing.rolling_windows:
        if window < 1:
            raise ValueError(f"Rolling window must be >= 1, got {window}.")
        col_name = f"cnt_rolling_mean_{window}"
        features[col_name] = cnt_series.rolling(window=window, min_periods=window).mean()
        rolling_feature_names.append(col_name)

    # 6. Optional operational weather forecast hook
    forecast_cols_used: list[str] = []
    if weather_forecast is not None:
        missing_fc = [c for c in _EXPECTED_FORECAST_COLUMNS if c not in weather_forecast.columns]
        if missing_fc:
            raise ValueError(
                f"weather_forecast missing required columns: {missing_fc}"
            )
        if len(weather_forecast) != len(features):
            raise ValueError(
                f"weather_forecast length ({len(weather_forecast)}) must match input length ({len(features)})."
            )
        fc_aligned = weather_forecast.reset_index(drop=True)
        for col in _EXPECTED_FORECAST_COLUMNS:
            features[col] = fc_aligned[col].astype(float)
            forecast_cols_used.append(col)

    # Hard guard against accidental leakage columns
    forbidden = set(cfg.dataset.excluded_columns) | {target_col, date_col}
    leaked = [c for c in features.columns if c in forbidden]
    if leaked:
        raise AssertionError(f"Forbidden columns leaked into feature matrix: {leaked}")

    max_lag = max(cfg.preprocessing.lag_features) if cfg.preprocessing.lag_features else 0
    max_roll = (max(cfg.preprocessing.rolling_windows) - 1) if cfg.preprocessing.rolling_windows else 0
    first_valid_feature_idx = max(max_lag, max_roll)

    metadata: dict[str, Any] = {
        "feature_names": [str(c) for c in features.columns],
        "n_raw_engineered_features": int(features.shape[1]),
        "first_valid_feature_index": int(first_valid_feature_idx),
        "excluded_columns": list(cfg.dataset.excluded_columns),
        "uses_future_actual_weather": False,
        "uses_optional_weather_forecast": bool(weather_forecast is not None),
        "zero_humidity_masked_as_nan": zero_hum_masked_count,
        "feature_groups": {
            "calendar_at_origin": ["yr", "holiday", "workingday", "season", "weathersit"],
            "cyclical_at_origin": ["mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos"],
            "deterministic_next_day_calendar": [
                "next_day_mnth_sin",
                "next_day_mnth_cos",
                "next_day_weekday_sin",
                "next_day_weekday_cos",
                "next_day_is_weekend",
            ],
            "historical_weather_at_origin": weather_cols,
            "causal_target_history": lag_feature_names + rolling_feature_names,
            "optional_weather_forecast": forecast_cols_used,
        },
    }

    logger.info(
        "Built %d causal features (first_valid_feature_index=%d)",
        features.shape[1],
        first_valid_feature_idx,
    )
    return features, metadata
