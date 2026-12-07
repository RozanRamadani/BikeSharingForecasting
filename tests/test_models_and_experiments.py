"""Pytest suite for Simple LSTM, Stacked LSTM, Random Forest, metrics, tuning, and persistence."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from python.evaluasi.evaluasi_skenario import tune_scenario_hyperparameters
from python.evaluasi.metrik_regresi import compute_regression_metrics
from python.pemodelan.lstm_bertingkat import StackedLSTMForecaster, build_stacked_lstm
from python.pemodelan.lstm_sederhana import SimpleLSTMForecaster, build_simple_lstm
from python.pemodelan.random_forest_regression import (
    RandomForestForecaster,
    build_random_forest,
)
from python.transformasi_data.minmax_scaler import FeaturePreprocessor, TargetScaler


def _make_synthetic_sequence_data(
    n_train: int = 24,
    n_val: int = 8,
    timesteps: int = 14,
    n_features: int = 29,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(0.0, 1.0, size=(n_train, timesteps, n_features))
    x_va = rng.normal(0.0, 1.0, size=(n_val, timesteps, n_features))
    y_tr = 4000.0 + 500.0 * x_tr[:, -1, 0] + rng.normal(0.0, 20.0, size=n_train)
    y_va = 4000.0 + 500.0 * x_va[:, -1, 0] + rng.normal(0.0, 20.0, size=n_val)
    return x_tr, y_tr, x_va, y_va


def _make_synthetic_tabular_data(
    n_train: int = 24,
    n_val: int = 8,
    n_features: int = 29,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(0.0, 1.0, size=(n_train, n_features))
    x_va = rng.normal(0.0, 1.0, size=(n_val, n_features))
    y_tr = 4000.0 + 500.0 * x_tr[:, 0] + rng.normal(0.0, 20.0, size=n_train)
    y_va = 4000.0 + 500.0 * x_va[:, 0] + rng.normal(0.0, 20.0, size=n_val)
    return x_tr, y_tr, x_va, y_va


def test_models_can_be_built() -> None:
    """Verify Simple LSTM, Stacked LSTM, and Random Forest construct cleanly."""
    m_simple = build_simple_lstm(input_shape=(14, 29), units=16, dropout=0.1, learning_rate=0.001)
    m_stacked = build_stacked_lstm(input_shape=(14, 29), units=(16, 8), dropout=0.1, learning_rate=0.001)
    m_rf = build_random_forest(n_estimators=10, random_seed=42)

    assert len(m_simple.layers) == 3
    assert len(m_stacked.layers) == 5
    assert m_rf.n_estimators == 10


def test_input_shapes_validated() -> None:
    """Verify LSTM models require 3D inputs and Random Forest requires 2D inputs."""
    simple = SimpleLSTMForecaster(units=8, epochs=2, batch_size=8)
    stacked = StackedLSTMForecaster(units=(8, 4), epochs=2, batch_size=8)
    rf = RandomForestForecaster(n_estimators=5)

    with pytest.raises(ValueError, match="3D input"):
        simple.fit(np.zeros((10, 29)), np.ones(10), np.zeros((4, 29)), np.ones(4))
    with pytest.raises(ValueError, match="3D input"):
        stacked.fit(np.zeros((10, 29)), np.ones(10), np.zeros((4, 29)), np.ones(4))
    with pytest.raises(ValueError, match="2D tabular input"):
        rf.fit(np.zeros((10, 14, 29)), np.ones(10))


def test_output_shapes_correct() -> None:
    """Verify all 3 forecasters emit 1D prediction arrays matching input batch size."""
    x_tr_seq, y_tr_seq, x_va_seq, y_va_seq = _make_synthetic_sequence_data()
    x_tr_tab, y_tr_tab, x_va_tab, y_va_tab = _make_synthetic_tabular_data()

    simple = SimpleLSTMForecaster(units=8, epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    stacked = StackedLSTMForecaster(units=(8, 4), epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    rf = RandomForestForecaster(n_estimators=10, n_jobs=1).fit(x_tr_tab, y_tr_tab, x_va_tab, y_va_tab)

    assert simple.predict(x_va_seq).shape == (len(x_va_seq),)
    assert stacked.predict(x_va_seq).shape == (len(x_va_seq),)
    assert rf.predict(x_va_tab).shape == (len(x_va_tab),)


def test_predictions_are_finite() -> None:
    """Verify predictions from all 3 models contain zero NaN or inf values."""
    x_tr_seq, y_tr_seq, x_va_seq, y_va_seq = _make_synthetic_sequence_data()
    x_tr_tab, y_tr_tab, x_va_tab, _ = _make_synthetic_tabular_data()

    simple = SimpleLSTMForecaster(units=8, epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    stacked = StackedLSTMForecaster(units=(8, 4), epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    rf = RandomForestForecaster(n_estimators=10, n_jobs=1).fit(x_tr_tab, y_tr_tab)

    for preds in (simple.predict(x_va_seq), stacked.predict(x_va_seq), rf.predict(x_va_tab)):
        assert np.isfinite(preds).all()


def test_target_scaler_fit_train_only_and_inverse_transform() -> None:
    """Verify MinMaxScaler TargetScaler fits only on y_train and round-trips out-of-range values."""
    y_train = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    y_val = np.array([5000.0, 6000.0])

    ts = TargetScaler().fit(y_train)
    meta = ts.get_metadata()
    assert meta["method"] == "MinMaxScaler"
    assert meta["data_min"] == pytest.approx(1000.0)
    assert meta["data_max"] == pytest.approx(4000.0)

    scaled_train = ts.transform(y_train)
    assert float(scaled_train.min()) == pytest.approx(0.0)
    assert float(scaled_train.max()) == pytest.approx(1.0)

    scaled_val = ts.transform(y_val)
    restored_val = ts.inverse_transform(scaled_val)
    assert np.allclose(restored_val, y_val)


def test_model_bundles_save_and_load_without_retraining(tmp_path: Path) -> None:
    """Verify Simple LSTM, Stacked LSTM, and Random Forest reload identically without retraining."""
    import pandas as pd

    dummy_df = pd.DataFrame(
        {
            "yr": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "season": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0],
            "weathersit": [1.0, 2.0, 1.0, 3.0, 1.0, 2.0],
        }
    )
    prep = FeaturePreprocessor(use_pca=False).fit(dummy_df)

    x_tr_seq, y_tr_seq, x_va_seq, y_va_seq = _make_synthetic_sequence_data(n_features=13)
    x_tr_tab, y_tr_tab, x_va_tab, y_va_tab = _make_synthetic_tabular_data(n_features=13)

    simple = SimpleLSTMForecaster(units=8, epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    stacked = StackedLSTMForecaster(units=(8, 4), epochs=2, batch_size=8).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    rf = RandomForestForecaster(n_estimators=10, n_jobs=1).fit(x_tr_tab, y_tr_tab)

    for forecaster, x_eval in ((simple, x_va_seq), (stacked, x_va_seq), (rf, x_va_tab)):
        bundle_dir = tmp_path / forecaster.model_family
        meta = {
            "model": {
                "name": forecaster.model_family,
                "family": forecaster.model_family,
                "random_seed": 42,
                "hyperparameters": forecaster.get_hyperparameters(),
            }
        }
        forecaster.save_bundle(bundle_dir, preprocessor=prep, metadata=meta)
        reloaded, loaded_prep, loaded_meta = type(forecaster).from_bundle(bundle_dir)

        assert loaded_prep.is_fitted
        assert loaded_meta["model"]["family"] == forecaster.model_family
        assert np.allclose(forecaster.predict(x_eval), reloaded.predict(x_eval), atol=1e-5)


@pytest.mark.parametrize("n_features", [29, 13])
def test_random_forest_supports_pca_and_non_pca(n_features: int) -> None:
    """Verify Random Forest handles both non-PCA (29) and PCA (13) feature spaces."""
    x_tr, y_tr, x_va, _ = _make_synthetic_tabular_data(n_features=n_features)
    rf = RandomForestForecaster(n_estimators=10, n_jobs=1).fit(x_tr, y_tr)
    preds = rf.predict(x_va)
    assert preds.shape == (len(x_va),)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("n_features", [29, 13])
def test_lstm_models_support_pca_and_non_pca(n_features: int) -> None:
    """Verify Simple LSTM and Stacked LSTM support both non-PCA (29) and PCA (13) inputs."""
    x_tr, y_tr, x_va, y_va = _make_synthetic_sequence_data(n_features=n_features)
    simple = SimpleLSTMForecaster(units=8, epochs=2, batch_size=8).fit(x_tr, y_tr, x_va, y_va)
    stacked = StackedLSTMForecaster(units=(8, 4), epochs=2, batch_size=8).fit(x_tr, y_tr, x_va, y_va)

    assert simple.predict(x_va).shape == (len(x_va),)
    assert stacked.predict(x_va).shape == (len(x_va),)


def test_model_reproducibility() -> None:
    """Verify fixed random seed yields reproducible Random Forest and Simple LSTM predictions."""
    x_tr_tab, y_tr_tab, x_va_tab, _ = _make_synthetic_tabular_data()
    rf1 = RandomForestForecaster(n_estimators=15, random_seed=42, n_jobs=1).fit(x_tr_tab, y_tr_tab)
    rf2 = RandomForestForecaster(n_estimators=15, random_seed=42, n_jobs=1).fit(x_tr_tab, y_tr_tab)
    assert np.array_equal(rf1.predict(x_va_tab), rf2.predict(x_va_tab))

    x_tr_seq, y_tr_seq, x_va_seq, y_va_seq = _make_synthetic_sequence_data()
    s1 = SimpleLSTMForecaster(units=8, epochs=3, batch_size=8, random_seed=42).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    s2 = SimpleLSTMForecaster(units=8, epochs=3, batch_size=8, random_seed=42).fit(x_tr_seq, y_tr_seq, x_va_seq, y_va_seq)
    assert np.allclose(s1.predict(x_va_seq), s2.predict(x_va_seq), rtol=1e-4, atol=1e-2)


def test_metrics_computed_accurately() -> None:
    """Verify MSE, RMSE, MAE, MAPE, sMAPE calculations and zero-actual MAPE guard."""
    y_true = np.array([100.0, 200.0, 400.0])
    y_pred = np.array([110.0, 180.0, 400.0])
    m = compute_regression_metrics(y_true, y_pred)

    expected_mse = (10.0**2 + 20.0**2 + 0.0) / 3.0
    expected_mae = (10.0 + 20.0 + 0.0) / 3.0
    expected_mape = ((10.0 / 100.0) + (20.0 / 200.0) + 0.0) / 3.0 * 100.0

    assert m["mse"] == pytest.approx(expected_mse)
    assert m["rmse"] == pytest.approx(np.sqrt(expected_mse))
    assert m["mae"] == pytest.approx(expected_mae)
    assert m["mape"] == pytest.approx(expected_mape)
    assert m["zero_actual_excluded_count"] == 0

    m_zero = compute_regression_metrics(np.array([0.0, 100.0]), np.array([10.0, 110.0]))
    assert m_zero["zero_actual_excluded_count"] == 1
    assert m_zero["mape"] == pytest.approx(10.0)
    assert np.isfinite(m_zero["smape"])


def test_tuning_does_not_use_test_set() -> None:
    """Verify tuning function signature and behavior exclude test data entirely."""
    sig = inspect.signature(tune_scenario_hyperparameters)
    param_names = set(sig.parameters.keys())
    assert "x_test" not in param_names
    assert "y_test" not in param_names

    x_tr, y_tr, x_va, y_va = _make_synthetic_tabular_data(n_features=13)
    grid = [
        {"n_estimators": 5, "max_depth": 3, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0},
        {"n_estimators": 10, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0},
    ]
    best_params, trials, elapsed = tune_scenario_hyperparameters(
        model_family="random_forest",
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_va,
        y_val=y_va,
        tuning_grid=grid,
        early_stopping_cfg={},
        random_seed=42,
    )
    assert best_params in grid
    assert len(trials) == 2
    assert elapsed >= 0.0


def test_all_12_persisted_model_artifacts_have_consistent_metadata() -> None:
    """Verify all 12 scenario-horizon bundles under models/ exist with valid artifacts & metadata."""
    expected_map = {
        1: ("simple_lstm", False),
        2: ("stacked_lstm", False),
        3: ("simple_lstm", True),
        4: ("stacked_lstm", True),
        5: ("random_forest", False),
        6: ("random_forest", True),
    }

    for sc_id, (family, use_pca) in expected_map.items():
        for horizon in ("daily", "weekly"):
            b_dir = Path("models") / family / f"scenario_{sc_id}_{horizon}"
            meta_file = b_dir / "metadata.json"
            prep_file = b_dir / "preprocessor.joblib"
            assert meta_file.is_file(), f"Missing metadata: {meta_file}"
            assert prep_file.is_file(), f"Missing preprocessor: {prep_file}"

            with meta_file.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)

            assert meta["scenario"]["scenario_id"] == sc_id
            assert meta["scenario"]["horizon"] == horizon
            assert meta["scenario"]["use_pca"] is use_pca
            assert meta["model"]["family"] == family
            assert meta["model"]["random_seed"] == 42
            assert meta["preprocessing"]["scaler"] == "MinMaxScaler"
            assert meta["preprocessing"]["pca_enabled"] is use_pca

            if family in ("simple_lstm", "stacked_lstm"):
                assert (b_dir / "model.keras").is_file()
                assert (b_dir / "target_scaler.joblib").is_file()
                assert meta["model"]["target_scaling"]["method"] == "MinMaxScaler"
            else:
                assert (b_dir / "model.joblib").is_file()
