"""Controlled tuning, training, evaluation, and retrieval for Scenarios 1–6."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from src.config import load_config
from src.data.loader import load_dataset
from src.evaluation.metrics import compute_overfitting_summary, compute_regression_metrics
from src.evaluation.reporting import export_experiment_reports
from src.models.base import load_model_bundle
from src.models.random_forest import RandomForestForecaster
from src.models.simple_lstm import SimpleLSTMForecaster
from src.models.stacked_lstm import StackedLSTMForecaster
from src.preprocessing.pipeline import preprocess_data

logger = logging.getLogger(__name__)


def load_experiment_config(exp_config_path: str | Path = "configs/experiments.yaml") -> dict[str, Any]:
    """Load hyperparameter grids, EarlyStopping, and seed config from YAML."""
    path = Path(exp_config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh) or {})


def _model_family_from_name(model_name: str) -> str:
    lower = model_name.lower()
    if "stacked" in lower:
        return "stacked_lstm"
    if "simple" in lower:
        return "simple_lstm"
    if "random forest" in lower:
        return "random_forest"
    raise ValueError(f"Unknown model name in config: {model_name!r}")


def _build_forecaster(
    model_family: str,
    params: dict[str, Any],
    early_stopping_cfg: dict[str, Any],
    random_seed: int,
) -> SimpleLSTMForecaster | StackedLSTMForecaster | RandomForestForecaster:
    if model_family == "simple_lstm":
        return SimpleLSTMForecaster(
            units=int(params["units"]),
            dropout=float(params["dropout"]),
            learning_rate=float(params["learning_rate"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            patience=int(early_stopping_cfg.get("patience", 12)),
            min_delta=float(early_stopping_cfg.get("min_delta", 0.0001)),
            random_seed=random_seed,
        )
    if model_family == "stacked_lstm":
        return StackedLSTMForecaster(
            units=params["units"],
            dropout=float(params["dropout"]),
            learning_rate=float(params["learning_rate"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            patience=int(early_stopping_cfg.get("patience", 12)),
            min_delta=float(early_stopping_cfg.get("min_delta", 0.0001)),
            random_seed=random_seed,
        )
    if model_family == "random_forest":
        return RandomForestForecaster(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            random_seed=random_seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model_family: {model_family!r}")


def tune_scenario_hyperparameters(
    model_family: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    tuning_grid: list[dict[str, Any]],
    early_stopping_cfg: dict[str, Any],
    random_seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """Select optimal hyperparameters strictly using train and validation splits.

    Notice that test data (``X_test``, ``y_test``) is never accepted as an
    argument, guaranteeing zero test-set tuning leakage.

    Returns:
        Tuple ``(best_params, trials_log, tuning_time_sec)``.
    """
    if not tuning_grid:
        raise ValueError("tuning_grid must contain at least one candidate configuration.")

    t_start = time.perf_counter()
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_val_rmse = float("inf")

    for idx, candidate in enumerate(tuning_grid, start=1):
        forecaster = _build_forecaster(
            model_family=model_family,
            params=candidate,
            early_stopping_cfg=early_stopping_cfg,
            random_seed=random_seed,
        )
        forecaster.fit(x_train, y_train, x_val, y_val)
        val_preds = forecaster.predict(x_val)
        val_metrics = compute_regression_metrics(y_val, val_preds)

        trial_entry: dict[str, Any] = {
            "trial": idx,
            "params": dict(candidate),
            "val_rmse": float(val_metrics["rmse"]),
            "val_mae": float(val_metrics["mae"]),
            "val_smape": float(val_metrics["smape"]),
            "train_time_sec": float(forecaster.train_time_sec),
        }
        if hasattr(forecaster, "best_epoch"):
            trial_entry["best_epoch"] = int(forecaster.best_epoch)
            trial_entry["epochs_trained"] = int(forecaster.epochs_trained)
        trials.append(trial_entry)

        if float(val_metrics["rmse"]) < best_val_rmse:
            best_val_rmse = float(val_metrics["rmse"])
            best_params = dict(candidate)

    total_tuning_sec = float(time.perf_counter() - t_start)
    assert best_params is not None
    return best_params, trials, total_tuning_sec


def _build_actual_vs_predicted(
    dates_meta: list[dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for meta, actual, pred in zip(dates_meta, y_true, y_pred):
        records.append(
            {
                "forecast_origin": meta["origin_date"],
                "target_start_date": meta["target_start_date"],
                "target_end_date": meta["target_end_date"],
                "target_period": (
                    meta["target_start_date"]
                    if meta["target_start_date"] == meta["target_end_date"]
                    else f"{meta['target_start_date']}..{meta['target_end_date']}"
                ),
                "actual_cnt": float(actual),
                "predicted_cnt": float(pred),
                "residual": float(actual - pred),
            }
        )
    return records


def run_single_scenario(
    scenario_id: int,
    horizon: Literal["daily", "weekly"],
    df: pd.DataFrame | None = None,
    config_path: str | Path = "configs/default.yaml",
    exp_config_path: str | Path = "configs/experiments.yaml",
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Run (or load cached) tuning, training, test evaluation, and persistence for 1 scenario."""
    cfg = load_config(config_path)
    exp_cfg = load_experiment_config(exp_config_path)

    if scenario_id not in cfg.scenarios:
        raise ValueError(f"Invalid scenario_id={scenario_id}. Expected 1..6.")

    scenario_spec = cfg.scenarios[scenario_id]
    model_name = str(scenario_spec["model"])
    use_pca = bool(scenario_spec["use_pca"])
    model_family = _model_family_from_name(model_name)
    random_seed = int(exp_cfg.get("random_seed", cfg.project.random_seed))

    bundle_dir = Path(exp_cfg.get("models_dir", "models")) / model_family / f"scenario_{scenario_id}_{horizon}"
    meta_file = bundle_dir / "metadata.json"
    avp_file = bundle_dir / "actual_vs_predicted.json"

    if not force_retrain and meta_file.is_file() and avp_file.is_file():
        with meta_file.open("r", encoding="utf-8") as fh:
            cached_meta = json.load(fh)
        with avp_file.open("r", encoding="utf-8") as fh:
            cached_avp = json.load(fh)
        logger.info("Loaded existing artifacts for Scenario %d (%s) without retraining.", scenario_id, horizon)
        return {**cached_meta, "actual_vs_predicted": cached_avp}

    data_df = df if df is not None else load_dataset(granularity="daily", config_path=config_path, sort_chronologically=True)
    prep_bundle = preprocess_data(
        data_df,
        horizon=horizon,
        use_pca=use_pca,
        config_path=config_path,
        save_artifacts=False,
    )

    rep_key = "random_forest" if model_family == "random_forest" else "lstm"
    x_train = prep_bundle[rep_key]["X_train"]
    x_val = prep_bundle[rep_key]["X_val"]
    x_test = prep_bundle[rep_key]["X_test"]
    y_train = prep_bundle["targets"]["y_train"]
    y_val = prep_bundle["targets"]["y_val"]
    y_test = prep_bundle["targets"]["y_test"]

    tuning_grid = list(exp_cfg["tuning_grids"][model_family])
    early_stopping_cfg = dict(exp_cfg.get("early_stopping", {}))

    logger.info(
        "Tuning Scenario %d (%s, PCA=%s, horizon=%s) across %d candidates...",
        scenario_id,
        model_name,
        use_pca,
        horizon,
        len(tuning_grid),
    )
    best_params, trials, tuning_time_sec = tune_scenario_hyperparameters(
        model_family=model_family,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        tuning_grid=tuning_grid,
        early_stopping_cfg=early_stopping_cfg,
        random_seed=random_seed,
    )

    # Final training with best hyperparameters (deterministic seed)
    forecaster = _build_forecaster(
        model_family=model_family,
        params=best_params,
        early_stopping_cfg=early_stopping_cfg,
        random_seed=random_seed,
    )
    forecaster.fit(x_train, y_train, x_val, y_val)

    pred_train, _ = forecaster.predict_with_timing(x_train)
    pred_val, _ = forecaster.predict_with_timing(x_val)
    pred_test, inference_time_sec = forecaster.predict_with_timing(x_test)

    train_metrics = compute_regression_metrics(y_train, pred_train)
    val_metrics = compute_regression_metrics(y_val, pred_val)
    test_metrics = compute_regression_metrics(y_test, pred_test)
    overfitting = compute_overfitting_summary(train_metrics, val_metrics, test_metrics)

    actual_vs_predicted = _build_actual_vs_predicted(
        prep_bundle["target_dates"]["test"],
        y_test,
        pred_test,
    )

    input_repr = (
        f"14-day sequence ({x_train.shape[1]}x{x_train.shape[2]})"
        if rep_key == "lstm"
        else f"origin-t tabular ({x_train.shape[1]} features)"
    )

    target_scaling_meta = (
        {"fit_on": "y_train_only", **forecaster.target_scaler.get_metadata()}
        if hasattr(forecaster, "target_scaler")
        else {"method": None, "fit_on": None}
    )

    result_metadata: dict[str, Any] = {
        "model": {
            "name": model_name,
            "family": model_family,
            "artifact_path": (
                (bundle_dir / ("model.joblib" if model_family == "random_forest" else "model.keras")).as_posix()
            ),
            "random_seed": random_seed,
            "hyperparameters": forecaster.get_hyperparameters(),
            "target_scaling": target_scaling_meta,
        },
        "metrics": {
            **test_metrics,
            "train_time_sec": float(forecaster.train_time_sec),
            "inference_time_sec": float(inference_time_sec),
        },
        "split_metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "overfitting_summary": overfitting,
        "scenario": {
            "scenario_id": int(scenario_id),
            "model_type": model_name,
            "use_pca": use_pca,
            "horizon": horizon,
            "split_strategy": "chronological_80_20",
            "input_representation": input_repr,
            "fair_comparison_note": (
                "LSTM consumes 14-day 3D sequences while Random Forest consumes origin-t 2D "
                "engineered features (including causal lags & rolling means); both evaluate "
                "identical chronological targets and leakage rules."
            ),
            "academic_status": str(scenario_spec.get("academic_status", "")),
        },
        "preprocessing": {
            **prep_bundle["preprocessing"],
            "split_boundaries": prep_bundle["split_boundaries"],
        },
        "tuning": {
            "selected_on": "validation_rmse",
            "tuning_time_sec": tuning_time_sec,
            "trials": trials,
        },
    }

    forecaster.save_bundle(
        bundle_dir=bundle_dir,
        preprocessor=prep_bundle["preprocessor"],
        metadata=result_metadata,
    )
    with avp_file.open("w", encoding="utf-8") as fh:
        json.dump(actual_vs_predicted, fh, indent=2)

    logger.info(
        "Completed Scenario %d (%s): Test RMSE=%.2f, MAE=%.2f, MAPE=%.2f%%, sMAPE=%.2f%%, Train=%.2fs",
        scenario_id,
        horizon,
        test_metrics["rmse"],
        test_metrics["mae"],
        test_metrics["mape"],
        test_metrics["smape"],
        forecaster.train_time_sec,
    )

    return {
        "predictions": [
            {
                "forecast_origin": r["forecast_origin"],
                "target_period": r["target_period"],
                "predicted_cnt": r["predicted_cnt"],
            }
            for r in actual_vs_predicted
        ],
        "actual_vs_predicted": actual_vs_predicted,
        **result_metadata,
    }


def run_experiments(
    scenarios: list[int] | None = None,
    horizons: list[Literal["daily", "weekly"]] | None = None,
    config_path: str | Path = "configs/default.yaml",
    exp_config_path: str | Path = "configs/experiments.yaml",
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Execute experiments across requested scenarios and horizons and export reports."""
    cfg = load_config(config_path)
    target_scenarios = scenarios if scenarios is not None else sorted(cfg.scenarios.keys())
    target_horizons: list[Literal["daily", "weekly"]] = (
        horizons if horizons is not None else ["daily", "weekly"]
    )

    df = load_dataset(granularity="daily", config_path=config_path, sort_chronologically=True)
    results: list[dict[str, Any]] = []

    for horizon in target_horizons:
        for sc_id in target_scenarios:
            res = run_single_scenario(
                scenario_id=sc_id,
                horizon=horizon,
                df=df,
                config_path=config_path,
                exp_config_path=exp_config_path,
                force_retrain=force_retrain,
            )
            results.append(res)

    return export_experiment_reports(
        results=results,
        metrics_dir=cfg.reports.metrics_dir,
        figures_dir=cfg.reports.figures_dir,
    )


def get_evaluation_results(
    horizon: Literal["daily", "weekly"] | None = None,
    scenario_id: int | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Read persisted experiment evaluation results without retraining models."""
    cfg = load_config(config_path)
    all_json = cfg.reports.metrics_dir / "experiment_results_all.json"
    if not all_json.is_file():
        raise FileNotFoundError(
            f"Evaluation results not found at {all_json}. Run run_experiments() first."
        )
    with all_json.open("r", encoding="utf-8") as fh:
        payload: dict[str, Any] = json.load(fh)

    scenarios_list = payload.get("scenarios", [])
    if horizon is not None:
        scenarios_list = [s for s in scenarios_list if s["scenario"]["horizon"] == horizon]
    if scenario_id is not None:
        scenarios_list = [s for s in scenarios_list if int(s["scenario"]["scenario_id"]) == int(scenario_id)]

    return {
        "best_by_horizon": payload.get("best_by_horizon", {}),
        "retrospective_best_by_horizon": payload.get("retrospective_best_by_horizon", {}),
        "pca_comparison": payload.get("pca_comparison", {}),
        "scenarios": scenarios_list,
    }


def get_best_model(
    horizon: Literal["daily", "weekly"] = "daily",
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Identify the best scenario-horizon model without retraining.

    Defaults to ``selection_split="val"`` so model selection remains strictly
    unbiased (using validation metrics only). Passing ``selection_split="test"``
    performs explicit retrospective ranking on held-out test metrics.
    """
    if horizon not in ("daily", "weekly"):
        raise ValueError(f"horizon must be 'daily' or 'weekly', got {horizon!r}.")
    if selection_split not in ("val", "test"):
        raise ValueError(f"selection_split must be 'val' or 'test', got {selection_split!r}.")

    eval_data = get_evaluation_results(horizon=horizon, config_path=config_path)
    candidates = eval_data["scenarios"]
    if not candidates:
        raise ValueError(f"No evaluated scenarios found for horizon={horizon!r}.")

    def _metric_value(item: dict[str, Any]) -> float | None:
        if selection_split == "val":
            return item["split_metrics"]["val"].get(selection_metric)
        return item["metrics"].get(selection_metric)

    valid = [c for c in candidates if _metric_value(c) is not None]
    if not valid:
        raise ValueError(
            f"No candidates have non-null metric {selection_metric!r} for horizon={horizon!r}."
        )
    best = min(valid, key=lambda c: float(_metric_value(c)))  # type: ignore[arg-type]
    selection_basis = (
        "unbiased_validation_selection"
        if selection_split == "val"
        else "retrospective_test_evaluation"
    )
    return {
        "scenario_id": best["scenario"]["scenario_id"],
        "horizon": horizon,
        "selection_metric": selection_metric,
        "selection_split": selection_split,
        "selection_basis": selection_basis,
        "model": best["model"],
        "validation_metrics": best["split_metrics"]["val"],
        "metrics": best["metrics"],
        "scenario": best["scenario"],
        "preprocessing": best["preprocessing"],
        "artifact_path": best["model"]["artifact_path"],
    }


def load_best_model(
    horizon: Literal["daily", "weekly"] = "daily",
    scenario_id: int | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Load persisted model artifact + paired preprocessor + optional target scaler."""
    if horizon not in ("daily", "weekly"):
        raise ValueError(f"horizon must be 'daily' or 'weekly', got {horizon!r}.")

    if scenario_id is None:
        best_info = get_best_model(
            horizon=horizon,
            selection_metric=selection_metric,
            selection_split=selection_split,
            config_path=config_path,
        )
        bundle_dir = Path(best_info["artifact_path"]).parent
    else:
        cfg = load_config(config_path)
        if int(scenario_id) not in cfg.scenarios:
            raise ValueError(
                f"Invalid scenario_id={scenario_id!r}. Expected one of {sorted(cfg.scenarios.keys())}."
            )
        model_name = str(cfg.scenarios[int(scenario_id)]["model"])
        family = _model_family_from_name(model_name)
        bundle_dir = Path("models") / family / f"scenario_{int(scenario_id)}_{horizon}"

    return load_model_bundle(bundle_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Bike Sharing Forecasting experiments.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["all"],
        help="Scenario IDs (1..6) or 'all'.",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        choices=["daily", "weekly"],
        default=["daily", "weekly"],
        help="Forecasting horizons to execute.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force retraining even if persisted artifacts already exist.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    scenario_ids: list[int] | None = (
        None if "all" in [s.lower() for s in args.scenarios] else [int(s) for s in args.scenarios]
    )
    run_experiments(
        scenarios=scenario_ids,
        horizons=args.horizons,
        force_retrain=args.force_retrain,
    )
