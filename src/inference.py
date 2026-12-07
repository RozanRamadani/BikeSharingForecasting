"""Backend inference engine for Daily (t+1) and Weekly (7-day total) forecasting."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.loader import load_dataset
from src.features.engineering import build_causal_features
from src.pipelines.experiment_runner import load_best_model
from src.preprocessing.splitter import (
    compute_chronological_split,
    compute_horizon_origin_indices,
)
from src.sequence_generator import (
    build_lstm_sequences,
    build_rf_tabular_features,
    generate_horizon_targets,
)

logger = logging.getLogger(__name__)

_REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    "dteday",
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "cnt",
)


def _validate_bundle(
    bundle: Any,
    expected_horizon: Literal["daily", "weekly"],
) -> None:
    """Validate a loaded model bundle against required inference contracts."""
    if not isinstance(bundle, dict):
        raise TypeError(f"model_bundle must be a dict, got {type(bundle).__name__}.")

    for key in ("model", "model_family", "preprocessor", "metadata"):
        if key not in bundle:
            raise ValueError(f"model_bundle missing required key {key!r}.")

    preprocessor = bundle["preprocessor"]
    if not getattr(preprocessor, "is_fitted", False):
        raise ValueError("model_bundle['preprocessor'] is not fitted.")

    model_family = str(bundle["model_family"])
    if model_family in ("simple_lstm", "stacked_lstm"):
        target_scaler = bundle.get("target_scaler")
        if target_scaler is None or not getattr(target_scaler, "is_fitted", False):
            raise ValueError(f"LSTM model_bundle ({model_family}) requires a fitted target_scaler.")

    meta = bundle["metadata"]
    bundle_horizon = meta.get("scenario", {}).get("horizon")
    if bundle_horizon != expected_horizon:
        raise ValueError(
            f"Horizon mismatch: expected {expected_horizon!r}, "
            f"but loaded bundle is configured for {bundle_horizon!r}."
        )


def _validate_inference_dataframe(
    df: Any,
    min_rows: int,
    date_col: str = "dteday",
    target_col: str = "cnt",
) -> pd.DataFrame:
    """Validate caller-supplied inference DataFrame without mutating the input."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"input_data must be a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("input_data must not be empty.")

    missing_cols = [c for c in _REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"input_data is missing required columns: {missing_cols}.")

    if len(df) < min_rows:
        raise ValueError(
            f"input_data requires at least {min_rows} chronological daily rows "
            f"to build causal lags and sequence inputs; got {len(df)}."
        )

    work_df = df.copy().reset_index(drop=True)

    # Drop identifier/leakage columns immediately if caller passed raw schema
    for drop_col in ("instant", "casual", "registered"):
        if drop_col in work_df.columns:
            work_df = work_df.drop(columns=[drop_col])

    work_df[date_col] = pd.to_datetime(work_df[date_col], errors="coerce")
    if work_df[date_col].isna().any():
        raise ValueError(f"input_data contains unparseable dates in {date_col!r}.")
    if work_df[date_col].duplicated().any():
        raise ValueError("input_data contains duplicate dates; daily records must be unique.")
    if not work_df[date_col].is_monotonic_increasing:
        raise ValueError("input_data must be sorted in ascending chronological order by dteday.")

    required_numeric_cols = [c for c in _REQUIRED_INPUT_COLUMNS if c != date_col]
    for col in required_numeric_cols:
        try:
            coerced = pd.to_numeric(work_df[col], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"input_data column {col!r} must contain numeric values: {exc}"
            ) from exc
        if np.isinf(coerced).any():
            raise ValueError(f"input_data numeric column {col!r} contains infinite values.")
        work_df[col] = coerced

    if work_df[target_col].isna().any():
        raise ValueError(f"input_data target column {target_col!r} contains NaN values.")
    if (work_df[target_col].astype(float) < 0.0).any():
        raise ValueError(f"input_data target column {target_col!r} contains negative values.")

    return work_df


def _predict_from_bundle(
    bundle: dict[str, Any],
    x_input: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Run timed prediction on original ``cnt`` scale using a validated bundle."""
    model_obj = bundle["model"]
    model_family = str(bundle["model_family"])
    target_scaler = bundle.get("target_scaler")

    t0 = time.perf_counter()
    if model_family in ("simple_lstm", "stacked_lstm"):
        x_arr = np.asarray(x_input, dtype=np.float32)
        scaled_preds = model_obj.predict(x_arr, verbose=0).reshape(-1)
        preds = target_scaler.inverse_transform(scaled_preds)
    elif model_family == "random_forest":
        x_arr = np.asarray(x_input, dtype=np.float64)
        preds = model_obj.predict(x_arr).reshape(-1)
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")
    elapsed = float(time.perf_counter() - t0)

    preds_f64 = np.asarray(preds, dtype=np.float64).reshape(-1)
    if not np.isfinite(preds_f64).all():
        raise ValueError(f"Model {model_family!r} produced non-finite (NaN/inf) predictions.")
    return preds_f64, elapsed


def _run_inference(
    horizon: Literal["daily", "weekly"],
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Execute leakage-free Daily or Weekly inference in original ``cnt`` scale."""
    cfg = load_config(config_path)

    if model_bundle is not None:
        bundle = model_bundle
    else:
        bundle = load_best_model(
            horizon=horizon,
            scenario_id=scenario_id,
            selection_metric=selection_metric,
            selection_split=selection_split,
            config_path=config_path,
        )

    _validate_bundle(bundle, expected_horizon=horizon)

    preprocessor = bundle["preprocessor"]
    model_family = str(bundle["model_family"])
    meta = bundle["metadata"]
    is_lstm = model_family in ("simple_lstm", "stacked_lstm")

    window_size = int(meta["preprocessing"].get("window_size", cfg.preprocessing.window_size))
    first_valid_idx = int(meta["preprocessing"].get("first_valid_feature_index", 14))
    h_steps = 1 if horizon == "daily" else 7

    if input_data is None:
        # Mode A: Chronological test-set backtesting / evaluation inference
        df = load_dataset(granularity="daily", config_path=config_path, sort_chronologically=True)
        boundaries = compute_chronological_split(
            df,
            train_ratio=cfg.split.train_ratio,
            validation_ratio_of_train=cfg.split.validation_ratio_of_train,
            date_col=cfg.dataset.date_column,
        )
        feature_df, _ = build_causal_features(df, config=cfg)
        origins_map = compute_horizon_origin_indices(
            boundaries=boundaries,
            horizon_steps=h_steps,
            first_valid_feature_idx=first_valid_idx,
            window_size=window_size,
        )
        origins = origins_map["test"]

        transformed_valid = preprocessor.transform(feature_df.iloc[first_valid_idx:])
        transformed_full = np.full(
            (len(df), preprocessor.n_output_features),
            np.nan,
            dtype=np.float64,
        )
        transformed_full[first_valid_idx:] = transformed_valid

        x_infer = (
            build_lstm_sequences(transformed_full, origins, window_size)
            if is_lstm
            else build_rf_tabular_features(transformed_full, origins)
        )
        preds, live_infer_sec = _predict_from_bundle(bundle, x_infer)

        cnt_arr = df[cfg.dataset.target_column].to_numpy(dtype=np.float64)
        y_actual, date_records = generate_horizon_targets(
            cnt_arr,
            df[cfg.dataset.date_column],
            origins,
            horizon,
        )

        predictions: list[dict[str, Any]] = []
        actual_vs_predicted: list[dict[str, Any]] | None = []
        for rec, actual_val, pred_val in zip(date_records, y_actual, preds):
            target_period = (
                rec["target_start_date"]
                if h_steps == 1
                else f"{rec['target_start_date']}..{rec['target_end_date']}"
            )
            predictions.append(
                {
                    "forecast_origin": rec["origin_date"],
                    "target_period": target_period,
                    "target_start_date": rec["target_start_date"],
                    "target_end_date": rec["target_end_date"],
                    "predicted_cnt": float(pred_val),
                }
            )
            actual_vs_predicted.append(
                {
                    "forecast_origin": rec["origin_date"],
                    "target_period": target_period,
                    "target_start_date": rec["target_start_date"],
                    "target_end_date": rec["target_end_date"],
                    "actual_cnt": float(actual_val),
                    "predicted_cnt": float(pred_val),
                    "residual": float(actual_val - pred_val),
                }
            )
        mode = "test_split_evaluation"
    else:
        # Mode B: Caller-supplied chronological window (live forecasting + optional backtesting)
        min_rows = (first_valid_idx + window_size) if is_lstm else (first_valid_idx + 1)
        clean_df = _validate_inference_dataframe(
            input_data,
            min_rows=min_rows,
            date_col=cfg.dataset.date_column,
            target_col=cfg.dataset.target_column,
        )
        feature_df, _ = build_causal_features(clean_df, config=cfg)

        transformed_valid = preprocessor.transform(feature_df.iloc[first_valid_idx:])
        transformed_full = np.full(
            (len(clean_df), preprocessor.n_output_features),
            np.nan,
            dtype=np.float64,
        )
        transformed_full[first_valid_idx:] = transformed_valid

        first_origin = min_rows - 1
        origins = np.arange(first_origin, len(clean_df), dtype=np.int64)

        x_infer = (
            build_lstm_sequences(transformed_full, origins, window_size)
            if is_lstm
            else build_rf_tabular_features(transformed_full, origins)
        )
        preds, live_infer_sec = _predict_from_bundle(bundle, x_infer)

        dates = pd.to_datetime(clean_df[cfg.dataset.date_column]).reset_index(drop=True)
        cnt_arr = clean_df[cfg.dataset.target_column].to_numpy(dtype=np.float64)

        predictions = []
        avp_rows: list[dict[str, Any]] = []
        for idx, pred_val in zip(origins, preds):
            origin_dt = dates.iloc[int(idx)]
            start_dt = origin_dt + pd.Timedelta(days=1)
            end_dt = origin_dt + pd.Timedelta(days=h_steps)
            origin_str = origin_dt.strftime("%Y-%m-%d")
            start_str = start_dt.strftime("%Y-%m-%d")
            end_str = end_dt.strftime("%Y-%m-%d")
            target_period = start_str if h_steps == 1 else f"{start_str}..{end_str}"

            predictions.append(
                {
                    "forecast_origin": origin_str,
                    "target_period": target_period,
                    "target_start_date": start_str,
                    "target_end_date": end_str,
                    "predicted_cnt": float(pred_val),
                }
            )

            if int(idx) + h_steps < len(cnt_arr):
                actual_val = float(cnt_arr[int(idx) + 1 : int(idx) + 1 + h_steps].sum())
                avp_rows.append(
                    {
                        "forecast_origin": origin_str,
                        "target_period": target_period,
                        "target_start_date": start_str,
                        "target_end_date": end_str,
                        "actual_cnt": actual_val,
                        "predicted_cnt": float(pred_val),
                        "residual": float(actual_val - pred_val),
                    }
                )

        actual_vs_predicted = avp_rows if avp_rows else None
        mode = "custom_input_inference"

    pred_values = [float(p["predicted_cnt"]) for p in predictions]
    target_unit = (
        "cnt (next 1 day rental count)"
        if horizon == "daily"
        else "cnt (cumulative 7-day rental count)"
    )

    return {
        "predictions": predictions,
        "actual_vs_predicted": actual_vs_predicted,
        "model": meta["model"],
        "metrics": meta["metrics"],
        "validation_metrics": meta["split_metrics"]["val"],
        "scenario": meta["scenario"],
        "preprocessing": meta["preprocessing"],
        "inference_summary": {
            "mode": mode,
            "horizon": horizon,
            "target_unit": target_unit,
            "selection_split": selection_split if model_bundle is None and scenario_id is None else "explicit",
            "n_predictions": len(predictions),
            "latest_prediction": predictions[-1],
            "min_predicted_cnt": float(min(pred_values)),
            "max_predicted_cnt": float(max(pred_values)),
            "mean_predicted_cnt": float(np.mean(pred_values)),
            "live_inference_time_sec": live_infer_sec,
        },
    }


def predict_daily(
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Predict next-1-day bike rental count (``cnt``) in original units.

    Defaults to the validation-selected best Daily model under
    ``selection_split="val"``. When ``input_data`` is omitted, evaluates on the
    chronological test split so ``actual_vs_predicted`` is populated; when
    ``input_data`` (>= 28 chronological rows for LSTM, >= 15 for Random Forest)
    is supplied, forecasts ``t + 1`` for every valid origin up to the final
    observation.

    Args:
        input_data: Optional chronological DataFrame with historical feature/target rows.
        scenario_id: Optional explicit scenario (1–6). Overrides automatic selection.
        model_bundle: Optional preloaded bundle from ``load_best_model(horizon="daily")``.
        selection_metric: Validation/test ranking metric when ``scenario_id`` is None.
        selection_split: ``"val"`` (default, unbiased) or ``"test"`` (retrospective).
        config_path: Path to centralized YAML configuration.

    Returns:
        Standardized contract response dictionary containing ``predictions``,
        ``actual_vs_predicted``, ``model``, ``metrics``, ``validation_metrics``,
        ``scenario``, ``preprocessing``, and ``inference_summary``.
    """
    return _run_inference(
        horizon="daily",
        input_data=input_data,
        scenario_id=scenario_id,
        model_bundle=model_bundle,
        selection_metric=selection_metric,
        selection_split=selection_split,
        config_path=config_path,
    )


def predict_weekly(
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Predict cumulative next-7-day bike rental count (``sum(cnt[t+1:t+8])``).

    Defaults to the validation-selected best Weekly model under
    ``selection_split="val"``.

    Args:
        input_data: Optional chronological DataFrame with historical feature/target rows.
        scenario_id: Optional explicit scenario (1–6). Overrides automatic selection.
        model_bundle: Optional preloaded bundle from ``load_best_model(horizon="weekly")``.
        selection_metric: Validation/test ranking metric when ``scenario_id`` is None.
        selection_split: ``"val"`` (default, unbiased) or ``"test"`` (retrospective).
        config_path: Path to centralized YAML configuration.

    Returns:
        Standardized contract response dictionary in original cumulative 7-day
        ``cnt`` scale.
    """
    return _run_inference(
        horizon="weekly",
        input_data=input_data,
        scenario_id=scenario_id,
        model_bundle=model_bundle,
        selection_metric=selection_metric,
        selection_split=selection_split,
        config_path=config_path,
    )
