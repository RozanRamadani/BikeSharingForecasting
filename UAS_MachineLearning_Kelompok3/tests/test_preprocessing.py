"""Pytest suite for leakage-free chronological splitting, feature engineering, PCA, and sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python.pendukung.konfigurasi import AppConfig, load_config
from python.persiapan_time_series.feature_engineering import build_causal_features
from python.preprocessing_data.muat_dataset import compute_sha256, load_dataset
from python.preprocessing_data.pembagian_data import compute_chronological_split
from python.preprocessing_data.pipeline_preprocessing import preprocess_data
from python.transformasi_data.minmax_scaler import FeaturePreprocessor


@pytest.fixture(scope="module")
def app_config() -> AppConfig:
    """Load centralized YAML configuration."""
    return load_config("configs/default.yaml")


@pytest.fixture(scope="module")
def daily_df() -> pd.DataFrame:
    """Load chronological daily UCI Bike Sharing dataset."""
    return load_dataset(granularity="daily", parse_dates=True, sort_chronologically=True)


def test_chronological_split_boundaries(daily_df: pd.DataFrame, app_config: AppConfig) -> None:
    """Verify exact 80/20 outer split (584/147) and inner train/val chronological boundaries."""
    boundaries = compute_chronological_split(
        daily_df,
        train_ratio=app_config.split.train_ratio,
        validation_ratio_of_train=app_config.split.validation_ratio_of_train,
        date_col=app_config.dataset.date_column,
    )
    info = boundaries.to_dict()
    assert info["train_outer"]["rows"] == 584
    assert info["test"]["rows"] == 147
    assert info["train_inner"]["rows"] == 467
    assert info["validation"]["rows"] == 117
    assert info["train_inner"]["end_date"] < info["validation"]["start_date"]
    assert info["validation"]["end_date"] < info["test"]["start_date"]
    assert info["train_outer"]["start_date"] == "2011-01-01"
    assert info["test"]["end_date"] == "2012-12-31"


@pytest.mark.parametrize("horizon", ["daily", "weekly"])
def test_no_target_overlap_between_splits(
    daily_df: pd.DataFrame,
    horizon: str,
) -> None:
    """Verify target windows never overlap or cross between train, validation, and test."""
    bundle = preprocess_data(daily_df, horizon=horizon, use_pca=False)  # type: ignore[arg-type]
    dates = bundle["target_dates"]

    max_train_end = max(r["target_end_date"] for r in dates["train"])
    min_val_start = min(r["target_start_date"] for r in dates["val"])
    max_val_end = max(r["target_end_date"] for r in dates["val"])
    min_test_start = min(r["target_start_date"] for r in dates["test"])

    assert max_train_end < min_val_start
    assert max_val_end < min_test_start


def test_no_future_leakage_in_features_and_sequences(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify modifying future rows (> t) never changes causal features or sequences at origin t."""
    origin_t = 120
    perturbed_df = daily_df.copy()
    future_mask = perturbed_df.index > origin_t
    perturbed_df.loc[future_mask, "cnt"] = 99999
    perturbed_df.loc[future_mask, ["temp", "atemp", "hum", "windspeed"]] = 0.99
    perturbed_df.loc[future_mask, "weathersit"] = 3

    feats_orig, _ = build_causal_features(daily_df, config=app_config)
    feats_pert, _ = build_causal_features(perturbed_df, config=app_config)

    pd.testing.assert_frame_equal(
        feats_orig.iloc[: origin_t + 1],
        feats_pert.iloc[: origin_t + 1],
    )

    # Using a fixed train-fitted preprocessor, transforming perturbed future rows (> 120)
    # must leave sequences up to origin_t=120 completely unchanged.
    bundle_orig = preprocess_data(daily_df, horizon="daily", use_pca=True)
    preprocessor = bundle_orig["preprocessor"]
    from python.persiapan_time_series.sequence_generator import (
        build_lstm_sequences,
        build_rf_tabular_features,
    )

    first_valid = int(bundle_orig["preprocessing"]["first_valid_feature_index"])
    window_size = int(bundle_orig["preprocessing"]["window_size"])
    trans_orig = np.full((len(daily_df), preprocessor.n_output_features), np.nan)
    trans_pert = np.full((len(daily_df), preprocessor.n_output_features), np.nan)
    trans_orig[first_valid:] = preprocessor.transform(feats_orig.iloc[first_valid:])
    trans_pert[first_valid:] = preprocessor.transform(feats_pert.iloc[first_valid:])

    origins_up_to_t = np.array([27, 60, origin_t], dtype=np.int64)
    assert np.array_equal(
        build_lstm_sequences(trans_orig, origins_up_to_t, window_size),
        build_lstm_sequences(trans_pert, origins_up_to_t, window_size),
    )
    assert np.array_equal(
        build_rf_tabular_features(trans_orig, origins_up_to_t),
        build_rf_tabular_features(trans_pert, origins_up_to_t),
    )

    # End-to-end preprocess_data: perturbing rows > val_origin_t (500, strictly after Inner Train)
    # must produce bit-for-bit identical train AND validation sequences up to origin 500.
    val_origin_t = 500
    val_perturbed_df = daily_df.copy()
    val_future_mask = val_perturbed_df.index > val_origin_t
    val_perturbed_df.loc[val_future_mask, "cnt"] = 99999
    val_perturbed_df.loc[val_future_mask, ["temp", "atemp", "hum", "windspeed"]] = 0.99

    bundle_val_pert = preprocess_data(val_perturbed_df, horizon="daily", use_pca=True)
    val_origins = bundle_orig["origin_indices"]["val"]
    val_slice_idx = int(np.where(val_origins == val_origin_t)[0][0])

    assert np.array_equal(bundle_orig["lstm"]["X_train"], bundle_val_pert["lstm"]["X_train"])
    assert np.array_equal(
        bundle_orig["lstm"]["X_val"][: val_slice_idx + 1],
        bundle_val_pert["lstm"]["X_val"][: val_slice_idx + 1],
    )
    assert np.array_equal(
        bundle_orig["random_forest"]["X_val"][: val_slice_idx + 1],
        bundle_val_pert["random_forest"]["X_val"][: val_slice_idx + 1],
    )


def test_lag_features_exactness(daily_df: pd.DataFrame, app_config: AppConfig) -> None:
    """Verify causal cnt lag features match manual shifts of raw cnt."""
    feats, _ = build_causal_features(daily_df, config=app_config)
    cnt = daily_df["cnt"].to_numpy(dtype=np.float64)

    for idx in (14, 50, 200, 730):
        assert feats.loc[idx, "cnt_origin"] == pytest.approx(cnt[idx])
        assert feats.loc[idx, "cnt_lag_1"] == pytest.approx(cnt[idx - 1])
        assert feats.loc[idx, "cnt_lag_7"] == pytest.approx(cnt[idx - 7])
        assert feats.loc[idx, "cnt_lag_14"] == pytest.approx(cnt[idx - 14])


def test_rolling_mean_exactness(daily_df: pd.DataFrame, app_config: AppConfig) -> None:
    """Verify 7-day and 14-day rolling means use strictly [t-w+1..t] causal windows."""
    feats, _ = build_causal_features(daily_df, config=app_config)
    cnt = daily_df["cnt"].to_numpy(dtype=np.float64)

    assert np.isnan(feats.loc[5, "cnt_rolling_mean_7"])
    assert np.isnan(feats.loc[12, "cnt_rolling_mean_14"])

    for idx in (14, 100, 500, 730):
        expected_7 = float(np.mean(cnt[idx - 6 : idx + 1]))
        expected_14 = float(np.mean(cnt[idx - 13 : idx + 1]))
        assert feats.loc[idx, "cnt_rolling_mean_7"] == pytest.approx(expected_7)
        assert feats.loc[idx, "cnt_rolling_mean_14"] == pytest.approx(expected_14)


def test_daily_target_exactness(daily_df: pd.DataFrame) -> None:
    """Verify daily targets equal cnt[t + 1] across train, val, and test."""
    bundle = preprocess_data(daily_df, horizon="daily", use_pca=False)
    cnt = daily_df["cnt"].to_numpy(dtype=np.float64)

    for split_name in ("train", "val", "test"):
        origins = bundle["origin_indices"][split_name]
        targets = bundle["targets"][f"y_{split_name}"]
        expected = cnt[origins + 1]
        assert np.array_equal(targets, expected)


def test_weekly_target_exactness(daily_df: pd.DataFrame) -> None:
    """Verify weekly targets equal exact 7-day sum cnt[t+1:t+8] (not mean)."""
    bundle = preprocess_data(daily_df, horizon="weekly", use_pca=False)
    cnt = daily_df["cnt"].to_numpy(dtype=np.float64)

    for split_name in ("train", "val", "test"):
        origins = bundle["origin_indices"][split_name]
        targets = bundle["targets"][f"y_{split_name}"]
        expected = np.array([cnt[idx + 1 : idx + 8].sum() for idx in origins], dtype=np.float64)
        assert np.array_equal(targets, expected)
        # Ensure it is cumulative sum rather than 7-day mean
        assert float(np.mean(targets)) > 15000.0


def test_scaler_fitted_only_on_training_data(daily_df: pd.DataFrame) -> None:
    """Verify altering validation and test data does not change fitted MinMaxScaler statistics."""
    corrupted_df = daily_df.copy()
    corrupted_df.loc[467:, ["temp", "atemp", "hum", "windspeed"]] = 50.0
    corrupted_df.loc[467:, "cnt"] = 500000

    b_clean = preprocess_data(daily_df, horizon="daily", use_pca=False)
    b_corrupt = preprocess_data(corrupted_df, horizon="daily", use_pca=False)

    meta_clean = b_clean["preprocessing"]
    meta_corrupt = b_corrupt["preprocessing"]

    assert meta_clean["scaler"] == "MinMaxScaler"
    assert meta_clean["numeric_scaler_data_min"] == meta_corrupt["numeric_scaler_data_min"]
    assert meta_clean["numeric_scaler_data_max"] == meta_corrupt["numeric_scaler_data_max"]
    assert meta_clean["numeric_scaler_scale"] == meta_corrupt["numeric_scaler_scale"]
    assert meta_clean["numeric_imputer_statistics"] == meta_corrupt["numeric_imputer_statistics"]

    # Inner-train scaled features without PCA must lie within [0, 1]
    x_train_rf = b_clean["random_forest"]["X_train"]
    assert float(np.min(x_train_rf)) >= -1e-9
    assert float(np.max(x_train_rf)) <= 1.0 + 1e-9


def test_pca_fitted_only_on_training_data_and_not_on_target(daily_df: pd.DataFrame) -> None:
    """Verify PCA fits strictly on Inner Train features and never transforms target cnt."""
    corrupted_df = daily_df.copy()
    corrupted_df.loc[467:, ["temp", "atemp", "hum", "windspeed"]] = -99.0
    corrupted_df.loc[467:, "cnt"] = 999999

    b_clean_pca = preprocess_data(daily_df, horizon="daily", use_pca=True)
    b_corrupt_pca = preprocess_data(corrupted_df, horizon="daily", use_pca=True)
    b_clean_no_pca = preprocess_data(daily_df, horizon="daily", use_pca=False)

    pca_clean = b_clean_pca["preprocessor"].pca
    pca_corrupt = b_corrupt_pca["preprocessor"].pca
    assert pca_clean is not None and pca_corrupt is not None

    assert np.array_equal(pca_clean.components_, pca_corrupt.components_)
    assert np.array_equal(
        pca_clean.explained_variance_ratio_,
        pca_corrupt.explained_variance_ratio_,
    )
    assert sum(pca_clean.explained_variance_ratio_) >= 0.95

    # Targets remain untouched in original cnt scale regardless of PCA
    for y_key in ("y_train", "y_val", "y_test"):
        assert np.array_equal(
            b_clean_pca["targets"][y_key],
            b_clean_no_pca["targets"][y_key],
        )


def test_consistent_test_transform_after_persistence(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Verify persisted FeaturePreprocessor reproduces identical test transforms upon reload."""
    bundle = preprocess_data(daily_df, horizon="weekly", use_pca=True)
    artifact_file = tmp_path / "preprocessor_test.joblib"
    bundle["preprocessor"].save(artifact_file)

    reloaded = FeaturePreprocessor.load(artifact_file)
    feats, meta = build_causal_features(daily_df, config=app_config)
    first_valid = int(meta["first_valid_feature_index"])

    transformed_direct = bundle["preprocessor"].transform(feats.iloc[first_valid:])
    transformed_reloaded = reloaded.transform(feats.iloc[first_valid:])

    assert np.array_equal(transformed_direct, transformed_reloaded)


def test_lstm_and_rf_shapes_across_all_scenarios(daily_df: pd.DataFrame) -> None:
    """Verify exact 3D LSTM and 2D Random Forest shapes and finite outputs across horizons & PCA."""
    daily_no_pca = preprocess_data(daily_df, horizon="daily", use_pca=False)
    daily_pca = preprocess_data(daily_df, horizon="daily", use_pca=True)
    weekly_no_pca = preprocess_data(daily_df, horizon="weekly", use_pca=False)
    weekly_pca = preprocess_data(daily_df, horizon="weekly", use_pca=True)

    n_no_pca = daily_no_pca["preprocessing"]["n_features_after_pca"]
    n_pca = daily_pca["preprocessing"]["n_features_after_pca"]
    assert n_no_pca == 29
    assert 1 <= n_pca < n_no_pca

    assert daily_no_pca["lstm"]["X_train"].shape == (439, 14, n_no_pca)
    assert daily_no_pca["lstm"]["X_val"].shape == (117, 14, n_no_pca)
    assert daily_no_pca["lstm"]["X_test"].shape == (147, 14, n_no_pca)
    assert daily_no_pca["random_forest"]["X_train"].shape == (439, n_no_pca)
    assert daily_no_pca["random_forest"]["X_test"].shape == (147, n_no_pca)

    assert daily_pca["lstm"]["X_test"].shape == (147, 14, n_pca)
    assert daily_pca["random_forest"]["X_test"].shape == (147, n_pca)

    assert weekly_no_pca["lstm"]["X_train"].shape == (433, 14, n_no_pca)
    assert weekly_no_pca["lstm"]["X_val"].shape == (111, 14, n_no_pca)
    assert weekly_no_pca["lstm"]["X_test"].shape == (141, 14, n_no_pca)
    assert weekly_pca["random_forest"]["X_test"].shape == (141, n_pca)

    for b in (daily_no_pca, daily_pca, weekly_no_pca, weekly_pca):
        for arr in b["lstm"].values():
            assert np.isfinite(arr).all()
        for arr in b["random_forest"].values():
            assert np.isfinite(arr).all()
        for arr in b["targets"].values():
            assert np.isfinite(arr).all()


def test_excluded_leakage_and_identifier_columns_absent(daily_df: pd.DataFrame) -> None:
    """Verify casual, registered, instant, and dteday never appear in predictors."""
    bundle = preprocess_data(daily_df, horizon="daily", use_pca=False)
    prep = bundle["preprocessing"]
    forbidden = {"instant", "casual", "registered", "dteday", "cnt"}

    assert forbidden.isdisjoint(set(prep["input_columns"]))
    assert forbidden.isdisjoint(set(prep["encoded_feature_names"]))


def test_reproducibility_and_raw_immutability(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify identical outputs across runs and unchanged raw dataset SHA-256."""
    hash_before = compute_sha256(app_config.dataset.daily_file)

    run1 = preprocess_data(daily_df, horizon="daily", use_pca=True)
    run2 = preprocess_data(daily_df, horizon="daily", use_pca=True)

    for key in ("X_train", "X_val", "X_test"):
        assert np.array_equal(run1["lstm"][key], run2["lstm"][key])
        assert np.array_equal(run1["random_forest"][key], run2["random_forest"][key])
    for key in ("y_train", "y_val", "y_test"):
        assert np.array_equal(run1["targets"][key], run2["targets"][key])

    hash_after = compute_sha256(app_config.dataset.daily_file)
    assert hash_before == hash_after
