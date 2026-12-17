"""Pytest unit tests for configuration, dataset loading, validation, and feature audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from python.pendukung.konfigurasi import AppConfig, load_config
from python.preprocessing_data.muat_dataset import (
    compute_sha256,
    load_dataset,
    verify_official_uci_url,
)
from python.preprocessing_data.validasi_data import (
    build_feature_audit_table,
    validate_dataset,
)


@pytest.fixture(scope="module")
def app_config() -> AppConfig:
    """Load centralized YAML configuration once per module."""
    return load_config("configs/default.yaml")


@pytest.fixture(scope="module")
def daily_df() -> pd.DataFrame:
    """Load the official raw daily dataset in read-only mode."""
    return load_dataset(granularity="daily", parse_dates=True, sort_chronologically=False)


def test_yaml_config_loads_and_validates(app_config: AppConfig) -> None:
    """Verify centralized YAML configuration structure and mandatory invariants."""
    assert app_config.project.random_seed == 42
    assert app_config.dataset.target_column == "cnt"
    assert app_config.dataset.date_column == "dteday"
    assert app_config.split.strategy == "chronological"
    assert app_config.split.train_ratio == pytest.approx(0.8)
    assert app_config.split.test_ratio == pytest.approx(0.2)
    assert "casual" in app_config.dataset.leakage_columns
    assert "registered" in app_config.dataset.leakage_columns
    assert "instant" in app_config.dataset.excluded_columns
    assert app_config.horizons["daily"].steps == 1
    assert app_config.horizons["weekly"].steps == 7
    assert "simple_lstm" in app_config.models_placeholder
    assert "stacked_lstm" in app_config.models_placeholder
    assert "random_forest" in app_config.models_placeholder


def test_load_daily_dataset(daily_df: pd.DataFrame) -> None:
    """Verify day.csv loads cleanly with expected shape and parsed datetime column."""
    assert not daily_df.empty
    assert daily_df.shape == (731, 16)
    assert pd.api.types.is_datetime64_any_dtype(daily_df["dteday"])


def test_schema_validation_valid_and_missing_column(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify schema validation passes on day.csv and fails when a column is missing."""
    report = validate_dataset(daily_df, config=app_config)
    assert report["schema"]["schema_valid"] is True
    assert report["is_valid"] is True

    broken_df = daily_df.drop(columns=["temp"])
    broken_report = validate_dataset(broken_df, config=app_config)
    assert broken_report["schema"]["schema_valid"] is False
    assert "temp" in broken_report["schema"]["missing_columns"]
    assert broken_report["is_valid"] is False


def test_target_column_availability(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify target 'cnt' is present on valid data and missing target fails validation."""
    report = validate_dataset(daily_df, config=app_config)
    assert report["target"]["target_present"] is True

    no_target_df = daily_df.drop(columns=["cnt"])
    no_target_report = validate_dataset(no_target_df, config=app_config)
    assert no_target_report["target"]["target_present"] is False
    assert no_target_report["is_valid"] is False


def test_duplicate_dates_detection(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify real data has zero duplicate dates and injected duplicates are caught."""
    report = validate_dataset(daily_df, config=app_config)
    assert report["duplicates"]["duplicate_dates_count"] == 0

    dup_df = pd.concat([daily_df.iloc[:5], daily_df.iloc[[2]]], ignore_index=True)
    dup_report = validate_dataset(dup_df, config=app_config)
    assert dup_report["duplicates"]["duplicate_dates_count"] == 1
    assert dup_report["is_valid"] is False


def test_chronological_date_order_validation(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify chronological order holds on day.csv and reversed order is rejected."""
    report = validate_dataset(daily_df, config=app_config)
    assert report["temporal"]["is_chronological"] is True
    assert report["temporal"]["out_of_order_count"] == 0

    reversed_df = daily_df.iloc[::-1].reset_index(drop=True)
    reversed_report = validate_dataset(reversed_df, config=app_config)
    assert reversed_report["temporal"]["is_chronological"] is False
    assert reversed_report["temporal"]["out_of_order_count"] > 0
    assert reversed_report["is_valid"] is False


def test_cnt_equals_casual_plus_registered_consistency(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify cnt == casual + registered consistency check catches tampering."""
    report = validate_dataset(daily_df, config=app_config)
    assert report["leakage_and_consistency"]["cnt_equals_casual_plus_registered"] is True
    assert report["leakage_and_consistency"]["mismatch_count"] == 0

    corrupted_df = daily_df.copy()
    corrupted_df.loc[0, "cnt"] = int(corrupted_df.loc[0, "cnt"]) + 10
    corrupted_report = validate_dataset(corrupted_df, config=app_config)
    assert corrupted_report["leakage_and_consistency"]["cnt_equals_casual_plus_registered"] is False
    assert corrupted_report["leakage_and_consistency"]["mismatch_count"] == 1
    assert corrupted_report["is_valid"] is False


def test_leakage_columns_identified(
    daily_df: pd.DataFrame,
    app_config: AppConfig,
) -> None:
    """Verify leakage and identifier columns are flagged in validator and feature audit."""
    report = validate_dataset(daily_df, config=app_config)
    assert set(report["leakage_and_consistency"]["leakage_columns_present"]) == {
        "casual",
        "registered",
    }

    audit_df = build_feature_audit_table(daily_df, config=app_config)
    roles = dict(zip(audit_df["column_name"], audit_df["role"]))
    assert roles["casual"] == "leakage"
    assert roles["registered"] == "leakage"
    assert roles["instant"] == "identifier"
    assert roles["cnt"] == "target"
    assert roles["dteday"] == "temporal_index"


def test_raw_dataset_immutable_after_loading_and_validation(app_config: AppConfig) -> None:
    """Verify loading and validating day.csv does not alter raw file bytes or hash."""
    raw_path: Path = app_config.dataset.daily_file
    hash_before = compute_sha256(raw_path)

    df = load_dataset(granularity="daily", parse_dates=True, sort_chronologically=True)
    _ = validate_dataset(df, config=app_config)
    _ = build_feature_audit_table(df, config=app_config)

    hash_after = compute_sha256(raw_path)
    assert hash_before == hash_after


def test_acquire_rejects_third_party_urls() -> None:
    """Verify non-UCI dataset download URLs are strictly rejected."""
    verify_official_uci_url(
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    )
    with pytest.raises(ValueError, match="Rejected non-official dataset URL"):
        verify_official_uci_url("https://example.com/bike_sharing.csv")
