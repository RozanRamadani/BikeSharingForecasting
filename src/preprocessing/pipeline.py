"""End-to-end leakage-free preprocessing pipeline supporting all 6 scenarios."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.features.engineering import build_causal_features
from src.preprocessing.splitter import (
    compute_chronological_split,
    compute_horizon_origin_indices,
)
from src.preprocessing.transformers import FeaturePreprocessor
from src.sequence_generator import (
    build_lstm_sequences,
    build_rf_tabular_features,
    generate_horizon_targets,
)

logger = logging.getLogger(__name__)


def preprocess_data(
    df: pd.DataFrame,
    horizon: Literal["daily", "weekly"] = "daily",
    use_pca: bool = False,
    config_path: str | Path = "configs/default.yaml",
    save_artifacts: bool = False,
    weather_forecast: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run leakage-free chronological splitting, feature engineering, scaling, PCA, and windowing.

    Fits imputers, ``OneHotEncoder``, ``MinMaxScaler``, and optional ``PCA``
    exclusively on valid Inner Train rows, then transforms validation and test
    slices identically without leaking future or target information.

    Args:
        df: Raw or loaded Bike Sharing DataFrame containing ``dteday`` and ``cnt``.
        horizon: Target forecasting horizon (``"daily"`` or ``"weekly"``).
        use_pca: Whether to apply train-fitted PCA after min-max scaling.
        config_path: Path to centralized YAML configuration.
        save_artifacts: Whether to persist the fitted ``FeaturePreprocessor`` via joblib.
        weather_forecast: Optional weather forecast DataFrame for operational inference.

    Returns:
        Dictionary containing split boundaries, LSTM 3D tensors, Random Forest 2D
        matrices, aligned targets, target date metadata, fitted ``FeaturePreprocessor``,
        and complete preprocessing/PCA metadata.
    """
    if horizon not in ("daily", "weekly"):
        raise ValueError(f"Unsupported horizon {horizon!r}. Expected 'daily' or 'weekly'.")

    cfg = load_config(config_path)
    date_col = cfg.dataset.date_column
    target_col = cfg.dataset.target_column

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"Input DataFrame must contain {date_col!r} and {target_col!r}.")

    work_df = df.copy()
    work_df[date_col] = pd.to_datetime(work_df[date_col], errors="coerce")
    if work_df[date_col].isna().any():
        raise ValueError(f"Found unparseable dates in {date_col!r}.")
    if not work_df[date_col].is_monotonic_increasing:
        raise ValueError(
            "Input DataFrame is not sorted chronologically. Sort by dteday before preprocessing."
        )
    if work_df[date_col].duplicated().any():
        raise ValueError("Duplicate dates detected; daily records must be uniquely dated.")
    if work_df[target_col].isna().any():
        raise ValueError(f"Target column {target_col!r} contains missing values.")

    work_df = work_df.reset_index(drop=True)

    # 1. Chronological split BEFORE any statistic-learning preprocessing
    boundaries = compute_chronological_split(
        work_df,
        train_ratio=cfg.split.train_ratio,
        validation_ratio_of_train=cfg.split.validation_ratio_of_train,
        date_col=date_col,
    )

    # 2. Causal feature engineering (drops instant, casual, registered; no future weather)
    feature_df, feature_meta = build_causal_features(
        work_df,
        config=cfg,
        weather_forecast=weather_forecast,
    )
    first_valid_idx = int(feature_meta["first_valid_feature_index"])

    # 3. Non-overlapping origin indices preserving historical context for val & test
    horizon_steps = cfg.horizons[horizon].steps
    window_size = cfg.preprocessing.window_size
    origins = compute_horizon_origin_indices(
        boundaries=boundaries,
        horizon_steps=horizon_steps,
        first_valid_feature_idx=first_valid_idx,
        window_size=window_size,
    )

    # 4. Fit imputers, encoders, MinMaxScaler, and optional PCA ONLY on Inner Train
    x_train_fit_slice = feature_df.iloc[first_valid_idx : boundaries.val_start_idx]
    preprocessor = FeaturePreprocessor(
        categorical_columns=cfg.preprocessing.categorical_columns,
        imputation_strategy=cfg.preprocessing.imputation_strategy,
        scaler_type=cfg.preprocessing.scaler,
        use_pca=use_pca,
        pca_variance_threshold=cfg.preprocessing.pca.variance_threshold,
        pca_svd_solver=cfg.preprocessing.pca.svd_solver,
        random_seed=cfg.project.random_seed,
    )
    preprocessor.fit(x_train_fit_slice)

    # 5. Transform valid feature rows identically using fitted preprocessor
    transformed_valid = preprocessor.transform(feature_df.iloc[first_valid_idx:])
    transformed_full = np.full(
        (len(work_df), preprocessor.n_output_features),
        np.nan,
        dtype=np.float64,
    )
    transformed_full[first_valid_idx:] = transformed_valid

    # 6. Build aligned LSTM (3D) & Random Forest (2D) inputs and horizon targets
    cnt_arr = work_df[target_col].to_numpy(dtype=np.float64)
    dates_series = work_df[date_col]

    x_train_lstm = build_lstm_sequences(transformed_full, origins["train"], window_size)
    x_val_lstm = build_lstm_sequences(transformed_full, origins["val"], window_size)
    x_test_lstm = build_lstm_sequences(transformed_full, origins["test"], window_size)

    x_train_rf = build_rf_tabular_features(transformed_full, origins["train"])
    x_val_rf = build_rf_tabular_features(transformed_full, origins["val"])
    x_test_rf = build_rf_tabular_features(transformed_full, origins["test"])

    y_train, dates_train = generate_horizon_targets(cnt_arr, dates_series, origins["train"], horizon)
    y_val, dates_val = generate_horizon_targets(cnt_arr, dates_series, origins["val"], horizon)
    y_test, dates_test = generate_horizon_targets(cnt_arr, dates_series, origins["test"], horizon)

    artifact_path: str | None = None
    if save_artifacts:
        pca_tag = "pca" if use_pca else "no_pca"
        out_file = cfg.preprocessing.artifacts_dir / f"preprocessor_{horizon}_{pca_tag}.joblib"
        saved_path = preprocessor.save(out_file)
        artifact_path = saved_path.as_posix()

    prep_meta = preprocessor.get_metadata()
    preprocessing_info: dict[str, Any] = {
        **prep_meta,
        "horizon": horizon,
        "horizon_steps": horizon_steps,
        "window_size": window_size,
        "dropped_columns": list(cfg.dataset.excluded_columns),
        "feature_groups": feature_meta["feature_groups"],
        "uses_future_actual_weather": feature_meta["uses_future_actual_weather"],
        "uses_optional_weather_forecast": feature_meta["uses_optional_weather_forecast"],
        "zero_humidity_masked_as_nan": feature_meta["zero_humidity_masked_as_nan"],
        "first_valid_feature_index": first_valid_idx,
        "fit_row_range_inclusive": [first_valid_idx, boundaries.val_start_idx - 1],
        "artifact_path": artifact_path,
    }

    shapes_summary = {
        "lstm": {
            "X_train": list(x_train_lstm.shape),
            "X_val": list(x_val_lstm.shape),
            "X_test": list(x_test_lstm.shape),
        },
        "random_forest": {
            "X_train": list(x_train_rf.shape),
            "X_val": list(x_val_rf.shape),
            "X_test": list(x_test_rf.shape),
        },
        "targets": {
            "y_train": list(y_train.shape),
            "y_val": list(y_val.shape),
            "y_test": list(y_test.shape),
        },
    }

    return {
        "horizon": horizon,
        "use_pca": bool(use_pca),
        "split_boundaries": boundaries.to_dict(),
        "origin_indices": origins,
        "lstm": {
            "X_train": x_train_lstm,
            "X_val": x_val_lstm,
            "X_test": x_test_lstm,
        },
        "random_forest": {
            "X_train": x_train_rf,
            "X_val": x_val_rf,
            "X_test": x_test_rf,
        },
        "targets": {
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
        },
        "target_dates": {
            "train": dates_train,
            "val": dates_val,
            "test": dates_test,
        },
        "shapes": shapes_summary,
        "preprocessor": preprocessor,
        "preprocessing": preprocessing_info,
    }


def generate_preprocessing_summary(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Run and summarize preprocessing across Daily/Weekly and No-PCA/PCA configurations."""
    cfg = load_config(config_path)
    df = load_dataset(granularity="daily", config_path=config_path, parse_dates=True, sort_chronologically=True)
    validation = validate_dataset(df, config=cfg)
    if not validation["is_valid"]:
        raise ValueError("Dataset failed validation prior to preprocessing summary generation.")

    configs: list[tuple[Literal["daily", "weekly"], bool]] = [
        ("daily", False),
        ("daily", True),
        ("weekly", False),
        ("weekly", True),
    ]

    variants: dict[str, Any] = {}
    for horizon, use_pca in configs:
        bundle = preprocess_data(
            df,
            horizon=horizon,
            use_pca=use_pca,
            config_path=config_path,
            save_artifacts=True,
        )
        key = f"{horizon}_{'pca' if use_pca else 'no_pca'}"
        variants[key] = {
            "horizon": horizon,
            "use_pca": use_pca,
            "shapes": bundle["shapes"],
            "target_date_ranges": {
                split_name: {
                    "count": len(records),
                    "first_origin": records[0]["origin_date"],
                    "first_target_start": records[0]["target_start_date"],
                    "first_target_end": records[0]["target_end_date"],
                    "last_origin": records[-1]["origin_date"],
                    "last_target_start": records[-1]["target_start_date"],
                    "last_target_end": records[-1]["target_end_date"],
                }
                for split_name, records in bundle["target_dates"].items()
            },
            "preprocessing": bundle["preprocessing"],
        }

    # Map each of the 6 scenarios to its exact input/target shapes
    scenario_shapes: dict[str, Any] = {}
    for scenario_id, spec in cfg.scenarios.items():
        use_pca = bool(spec["use_pca"])
        model_name = str(spec["model"])
        model_family = "random_forest" if "Random Forest" in model_name else "lstm"
        pca_key = "pca" if use_pca else "no_pca"
        scenario_shapes[str(scenario_id)] = {
            "scenario_id": scenario_id,
            "model": model_name,
            "use_pca": use_pca,
            "daily_shapes": {
                "X_train": variants[f"daily_{pca_key}"]["shapes"][model_family]["X_train"],
                "X_val": variants[f"daily_{pca_key}"]["shapes"][model_family]["X_val"],
                "X_test": variants[f"daily_{pca_key}"]["shapes"][model_family]["X_test"],
                "targets": variants[f"daily_{pca_key}"]["shapes"]["targets"],
            },
            "weekly_shapes": {
                "X_train": variants[f"weekly_{pca_key}"]["shapes"][model_family]["X_train"],
                "X_val": variants[f"weekly_{pca_key}"]["shapes"][model_family]["X_val"],
                "X_test": variants[f"weekly_{pca_key}"]["shapes"][model_family]["X_test"],
                "targets": variants[f"weekly_{pca_key}"]["shapes"]["targets"],
            },
        }

    summary = {
        "split_boundaries": variants["daily_no_pca"]["preprocessing"] and compute_chronological_split(
            df,
            train_ratio=cfg.split.train_ratio,
            validation_ratio_of_train=cfg.split.validation_ratio_of_train,
            date_col=cfg.dataset.date_column,
        ).to_dict(),
        "variants": variants,
        "scenario_shapes": scenario_shapes,
    }

    summary_path = cfg.reports.reports_dir / "preprocessing_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Saved preprocessing summary to %s", summary_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    generate_preprocessing_summary()
