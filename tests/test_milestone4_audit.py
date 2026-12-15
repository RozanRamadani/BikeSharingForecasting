"""Forensic audit verification tests for Milestone 4 artifacts, metrics, and selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python.evaluasi.evaluasi_skenario import get_best_model, load_experiment_config
from python.evaluasi.metrik_regresi import compute_regression_metrics
from python.pemodelan.lstm_bertingkat import StackedLSTMForecaster
from python.pemodelan.lstm_sederhana import SimpleLSTMForecaster
from python.pemodelan.manajemen_bundle import load_model_bundle
from python.pemodelan.random_forest_regression import RandomForestForecaster
from python.pendukung.konfigurasi import load_config
from python.persiapan_time_series.feature_engineering import build_causal_features
from python.persiapan_time_series.sequence_generator import (
    build_lstm_sequences,
    build_rf_tabular_features,
    generate_horizon_targets,
)
from python.preprocessing_data.muat_dataset import load_dataset
from python.preprocessing_data.pembagian_data import (
    compute_chronological_split,
    compute_horizon_origin_indices,
)


def test_tuning_summary_uses_predefined_counts_and_min_val_rmse() -> None:
    """Verify predefined candidate counts (6/6/12) match YAML and winners minimize val_rmse."""
    exp_cfg = load_experiment_config("configs/experiments.yaml")
    with open("reports/metrics/tuning_summary.json", "r", encoding="utf-8") as fh:
        tuning = json.load(fh)

    assert len(tuning) == 12
    expected_counts = {
        "Simple LSTM": len(exp_cfg["tuning_grids"]["simple_lstm"]),
        "Stacked LSTM": len(exp_cfg["tuning_grids"]["stacked_lstm"]),
        "Random Forest Regressor": len(exp_cfg["tuning_grids"]["random_forest"]),
    }
    assert expected_counts == {"Simple LSTM": 6, "Stacked LSTM": 6, "Random Forest Regressor": 12}

    for item in tuning:
        assert item["num_trials"] == expected_counts[item["model"]]
        min_trial = min(item["trials"], key=lambda t: t["val_rmse"])
        for param_key, param_val in min_trial["params"].items():
            assert item["best_hyperparameters"][param_key] == param_val

    assert sum(item["num_trials"] for item in tuning) == 96
    per_model_totals: dict[str, int] = {}
    for item in tuning:
        m = item["model"]
        per_model_totals[m] = per_model_totals.get(m, 0) + int(item["num_trials"])
    assert per_model_totals == {
        "Simple LSTM": 24,
        "Stacked LSTM": 24,
        "Random Forest Regressor": 48,
    }


def test_all_12_bundles_metrics_and_day_csv_alignment() -> None:
    """Verify all 12 bundles match day.csv ground truth, date windows, and saved metrics."""
    cfg = load_config("configs/default.yaml")
    df = load_dataset(granularity="daily", sort_chronologically=True)
    cnt_raw = df["cnt"].to_numpy(dtype=np.float64)
    dates_raw = pd.to_datetime(df["dteday"]).dt.strftime("%Y-%m-%d").tolist()
    date_to_idx = {d: i for i, d in enumerate(dates_raw)}

    boundaries = compute_chronological_split(
        df, cfg.split.train_ratio, cfg.split.validation_ratio_of_train, cfg.dataset.date_column
    )
    _, feat_meta = build_causal_features(df, config=cfg)
    first_valid = int(feat_meta["first_valid_feature_index"])

    family_map = {
        1: "simple_lstm",
        2: "stacked_lstm",
        3: "simple_lstm",
        4: "stacked_lstm",
        5: "random_forest",
        6: "random_forest",
    }

    for horizon in ("daily", "weekly"):
        h_steps = 1 if horizon == "daily" else 7
        origins = compute_horizon_origin_indices(
            boundaries, h_steps, first_valid, cfg.preprocessing.window_size
        )
        y_ref, _ = generate_horizon_targets(cnt_raw, df["dteday"], origins["test"], horizon)
        csv_df = pd.read_csv(f"reports/metrics/experiment_results_{horizon}.csv").set_index("scenario_id")

        for sc_id, family in family_map.items():
            b_dir = Path("models") / family / f"scenario_{sc_id}_{horizon}"
            with (b_dir / "metadata.json").open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            with (b_dir / "actual_vs_predicted.json").open("r", encoding="utf-8") as fh:
                avp = json.load(fh)

            actual_saved = np.array([r["actual_cnt"] for r in avp], dtype=np.float64)
            pred_saved = np.array([r["predicted_cnt"] for r in avp], dtype=np.float64)
            assert np.array_equal(actual_saved, y_ref)

            for r in avp:
                i_start = date_to_idx[r["target_start_date"]]
                i_end = date_to_idx[r["target_end_date"]]
                assert (i_end - i_start + 1) == h_steps
                assert r["actual_cnt"] == pytest.approx(float(cnt_raw[i_start : i_end + 1].sum()))

            recomp = compute_regression_metrics(actual_saved, pred_saved)
            for mk in ("mse", "rmse", "mae", "mape", "smape"):
                assert recomp[mk] == pytest.approx(meta["metrics"][mk], rel=1e-12, abs=1e-12)
                assert recomp[mk] == pytest.approx(float(csv_df.loc[sc_id, f"test_{mk}"]), rel=1e-12, abs=1e-12)


def test_all_12_bundles_reload_and_predict_consistently() -> None:
    """Verify reloading all 12 bundles reproduces exact saved predictions and shapes."""
    cfg = load_config("configs/default.yaml")
    df = load_dataset(granularity="daily", sort_chronologically=True)
    boundaries = compute_chronological_split(
        df, cfg.split.train_ratio, cfg.split.validation_ratio_of_train, cfg.dataset.date_column
    )
    feature_df, feat_meta = build_causal_features(df, config=cfg)
    first_valid = int(feat_meta["first_valid_feature_index"])

    cls_map = {
        1: ("simple_lstm", False, SimpleLSTMForecaster),
        2: ("stacked_lstm", False, StackedLSTMForecaster),
        3: ("simple_lstm", True, SimpleLSTMForecaster),
        4: ("stacked_lstm", True, StackedLSTMForecaster),
        5: ("random_forest", False, RandomForestForecaster),
        6: ("random_forest", True, RandomForestForecaster),
    }

    for horizon in ("daily", "weekly"):
        h_steps = 1 if horizon == "daily" else 7
        origins = compute_horizon_origin_indices(
            boundaries, h_steps, first_valid, cfg.preprocessing.window_size
        )
        for sc_id, (family, use_pca, cls) in cls_map.items():
            b_dir = Path("models") / family / f"scenario_{sc_id}_{horizon}"
            forecaster, prep, _ = cls.from_bundle(b_dir)
            raw_bundle = load_model_bundle(b_dir)

            assert prep.use_pca is use_pca
            expected_dims = 11 if use_pca else 29
            assert prep.n_output_features == expected_dims

            trans_valid = prep.transform(feature_df.iloc[first_valid:])
            trans_full = np.full((len(df), prep.n_output_features), np.nan, dtype=np.float64)
            trans_full[first_valid:] = trans_valid

            if family == "random_forest":
                assert forecaster.model.n_features_in_ == expected_dims
                assert raw_bundle["target_scaler"] is None
                x_test = build_rf_tabular_features(trans_full, origins["test"])
            else:
                assert forecaster.model.input_shape == (None, 14, expected_dims)
                assert raw_bundle["target_scaler"] is not None
                x_test = build_lstm_sequences(trans_full, origins["test"], cfg.preprocessing.window_size)

            with (b_dir / "actual_vs_predicted.json").open("r", encoding="utf-8") as fh:
                pred_saved = np.array([r["predicted_cnt"] for r in json.load(fh)], dtype=np.float64)

            pred_reloaded = forecaster.predict(x_test)
            assert np.allclose(pred_reloaded, pred_saved, atol=1e-6)


def test_best_model_selection_val_vs_retrospective_test() -> None:
    """Verify unbiased validation selection vs explicit retrospective test ranking."""
    daily_val = get_best_model(horizon="daily", selection_metric="rmse", selection_split="val")
    weekly_val = get_best_model(horizon="weekly", selection_metric="rmse", selection_split="val")
    assert daily_val["scenario_id"] == 1
    assert daily_val["selection_basis"] == "unbiased_validation_selection"
    assert weekly_val["scenario_id"] == 3
    assert weekly_val["selection_basis"] == "unbiased_validation_selection"

    daily_test = get_best_model(horizon="daily", selection_metric="rmse", selection_split="test")
    weekly_test = get_best_model(horizon="weekly", selection_metric="rmse", selection_split="test")
    assert daily_test["scenario_id"] == 1
    assert daily_test["selection_basis"] == "retrospective_test_evaluation"
    assert weekly_test["scenario_id"] == 1
    assert weekly_test["selection_basis"] == "retrospective_test_evaluation"
