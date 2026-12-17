"""End-to-end backend tests for python.aplikasi.api, inference validation, and error handling."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python.aplikasi import api
from python.pemodelan.manajemen_bundle import load_model_bundle


@pytest.fixture(scope="module")
def chronological_df() -> pd.DataFrame:
    """Load the official daily dataset in chronological order."""
    return api.load_dataset(granularity="daily", sort_chronologically=True)


def test_api_exports_complete_contract() -> None:
    """Verify all nine documented contract functions are exported and callable."""
    expected_funcs = [
        "load_dataset",
        "validate_dataset",
        "preprocess_data",
        "run_experiments",
        "get_evaluation_results",
        "get_best_model",
        "load_best_model",
        "predict_daily",
        "predict_weekly",
    ]
    assert set(api.__all__) == set(expected_funcs)
    for name in expected_funcs:
        fn = getattr(api, name, None)
        assert callable(fn), f"python.aplikasi.api.{name} must be callable"


def test_load_best_model_defaults_to_validation_selection() -> None:
    """Verify load_best_model uses unbiased validation selection by default (S1 daily, S3 weekly)."""
    daily_bundle = api.load_best_model(horizon="daily")
    weekly_bundle = api.load_best_model(horizon="weekly")

    assert daily_bundle["metadata"]["scenario"]["scenario_id"] == 1
    assert daily_bundle["model_family"] == "simple_lstm"
    assert daily_bundle["preprocessor"].is_fitted
    assert daily_bundle["preprocessor"].use_pca is False
    assert daily_bundle["metadata"]["preprocessing"]["scaler"] == "MinMaxScaler"
    assert daily_bundle["target_scaler"] is not None and daily_bundle["target_scaler"].is_fitted

    assert weekly_bundle["metadata"]["scenario"]["scenario_id"] == 3
    assert weekly_bundle["model_family"] == "simple_lstm"
    assert weekly_bundle["preprocessor"].is_fitted
    assert weekly_bundle["preprocessor"].use_pca is True
    assert weekly_bundle["metadata"]["preprocessing"]["scaler"] == "MinMaxScaler"
    assert weekly_bundle["target_scaler"] is not None and weekly_bundle["target_scaler"].is_fitted


def test_predict_daily_default_test_split_and_contract_schema() -> None:
    """Verify predict_daily() default mode matches saved Scenario 1 test evaluation in cnt scale."""
    result = api.predict_daily()

    required_keys = {
        "predictions",
        "actual_vs_predicted",
        "model",
        "metrics",
        "validation_metrics",
        "scenario",
        "preprocessing",
        "inference_summary",
    }
    assert required_keys.issubset(result.keys())
    assert result["scenario"]["scenario_id"] == 1
    assert result["scenario"]["horizon"] == "daily"
    assert result["preprocessing"]["scaler"] == "MinMaxScaler"
    assert len(result["predictions"]) == 147
    assert result["actual_vs_predicted"] is not None
    assert len(result["actual_vs_predicted"]) == 147

    preds = np.array([r["predicted_cnt"] for r in result["predictions"]], dtype=np.float64)
    assert np.isfinite(preds).all()
    # Original cnt scale check (not normalized [0, 1] values)
    assert float(np.mean(preds)) > 1000.0

    with open("models/simple_lstm/scenario_1_daily/actual_vs_predicted.json", "r", encoding="utf-8") as fh:
        saved_avp = json.load(fh)
    saved_preds = np.array([r["predicted_cnt"] for r in saved_avp], dtype=np.float64)
    assert np.allclose(preds, saved_preds, atol=1e-4)


def test_predict_weekly_default_test_split_and_contract_schema() -> None:
    """Verify predict_weekly() default mode matches saved Scenario 3 test evaluation in 7-day cnt scale."""
    result = api.predict_weekly()

    assert result["scenario"]["scenario_id"] == 3
    assert result["scenario"]["horizon"] == "weekly"
    assert result["preprocessing"]["scaler"] == "MinMaxScaler"
    assert len(result["predictions"]) == 141
    assert result["actual_vs_predicted"] is not None
    assert len(result["actual_vs_predicted"]) == 141

    preds = np.array([r["predicted_cnt"] for r in result["predictions"]], dtype=np.float64)
    assert np.isfinite(preds).all()
    # Cumulative 7-day cnt scale check
    assert float(np.mean(preds)) > 15000.0

    with open("models/simple_lstm/scenario_3_weekly/actual_vs_predicted.json", "r", encoding="utf-8") as fh:
        saved_avp = json.load(fh)
    saved_preds = np.array([r["predicted_cnt"] for r in saved_avp], dtype=np.float64)
    assert np.allclose(preds, saved_preds, atol=1e-3)


def test_predict_daily_and_weekly_live_unseen_future_window(chronological_df: pd.DataFrame) -> None:
    """Verify live 28-day window produces unseen future forecasts with actual_vs_predicted=None."""
    tail_clean = chronological_df.tail(28).drop(columns=["instant", "casual", "registered"])

    daily_res = api.predict_daily(input_data=tail_clean)
    weekly_res = api.predict_weekly(input_data=tail_clean)

    assert len(daily_res["predictions"]) == 1
    assert daily_res["actual_vs_predicted"] is None
    assert daily_res["predictions"][0]["forecast_origin"] == "2012-12-31"
    assert daily_res["predictions"][0]["target_period"] == "2013-01-01"
    assert daily_res["predictions"][0]["predicted_cnt"] > 500.0

    assert len(weekly_res["predictions"]) == 1
    assert weekly_res["actual_vs_predicted"] is None
    assert weekly_res["predictions"][0]["forecast_origin"] == "2012-12-31"
    assert weekly_res["predictions"][0]["target_period"] == "2013-01-01..2013-01-07"
    assert weekly_res["predictions"][0]["predicted_cnt"] > 10000.0


def test_predict_supports_random_forest_scenarios_and_preloaded_bundle(
    chronological_df: pd.DataFrame,
) -> None:
    """Verify Random Forest scenarios and preloaded model_bundle reuse work cleanly."""
    tail_15 = chronological_df.tail(15).drop(columns=["instant", "casual", "registered"])

    rf_daily = api.predict_daily(input_data=tail_15, scenario_id=5)
    rf_weekly = api.predict_weekly(input_data=tail_15, scenario_id=6)
    assert rf_daily["scenario"]["scenario_id"] == 5
    assert rf_daily["model"]["family"] == "random_forest"
    assert rf_weekly["scenario"]["scenario_id"] == 6
    assert rf_weekly["preprocessing"]["pca_enabled"] is True

    preloaded = api.load_best_model(horizon="daily")
    res_direct = api.predict_daily(input_data=chronological_df.tail(28))
    res_reused = api.predict_daily(input_data=chronological_df.tail(28), model_bundle=preloaded)
    assert res_direct["predictions"][0]["predicted_cnt"] == pytest.approx(
        res_reused["predictions"][0]["predicted_cnt"],
        abs=1e-5,
    )


def test_predict_drops_leakage_columns_consistently(chronological_df: pd.DataFrame) -> None:
    """Verify presence or absence of casual/registered/instant yields identical predictions."""
    tail_raw = chronological_df.tail(28)
    tail_clean = tail_raw.drop(columns=["instant", "casual", "registered"])

    res_raw = api.predict_daily(input_data=tail_raw)
    res_clean = api.predict_daily(input_data=tail_clean)

    assert res_raw["predictions"][0]["predicted_cnt"] == pytest.approx(
        res_clean["predictions"][0]["predicted_cnt"],
        abs=1e-6,
    )


def test_predict_consistency_across_repeated_calls(chronological_df: pd.DataFrame) -> None:
    """Verify repeated inference calls on identical inputs yield deterministic predictions."""
    tail = chronological_df.tail(30)
    d1 = api.predict_daily(input_data=tail)
    d2 = api.predict_daily(input_data=tail)
    w1 = api.predict_weekly(input_data=tail)
    w2 = api.predict_weekly(input_data=tail)

    assert np.allclose(
        [r["predicted_cnt"] for r in d1["predictions"]],
        [r["predicted_cnt"] for r in d2["predictions"]],
        atol=1e-6,
    )
    assert np.allclose(
        [r["predicted_cnt"] for r in w1["predictions"]],
        [r["predicted_cnt"] for r in w2["predictions"]],
        atol=1e-6,
    )


def test_invalid_inputs_raise_clear_errors(chronological_df: pd.DataFrame) -> None:
    """Verify validation rejects non-DataFrames, missing cols, insufficient rows, bad dates, and mismatches."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        api.predict_daily(input_data=[{"cnt": 100}])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must not be empty"):
        api.predict_daily(input_data=chronological_df.iloc[0:0])

    with pytest.raises(ValueError, match="missing required columns"):
        api.predict_daily(input_data=chronological_df.tail(28).drop(columns=["temp"]))

    with pytest.raises(ValueError, match="at least 28"):
        api.predict_daily(input_data=chronological_df.tail(20))

    with pytest.raises(ValueError, match="at least 15"):
        api.predict_weekly(input_data=chronological_df.tail(10), scenario_id=5)

    dup_df = pd.concat([chronological_df.tail(28), chronological_df.tail(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate dates"):
        api.predict_daily(input_data=dup_df)

    unsorted_df = chronological_df.tail(28).iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="ascending chronological order"):
        api.predict_daily(input_data=unsorted_df)

    neg_df = chronological_df.tail(28).copy()
    neg_df.iloc[0, neg_df.columns.get_loc("cnt")] = -5
    with pytest.raises(ValueError, match="negative values"):
        api.predict_daily(input_data=neg_df)

    nan_df = chronological_df.tail(28).copy()
    nan_df.iloc[-1, nan_df.columns.get_loc("cnt")] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        api.predict_daily(input_data=nan_df)

    bad_str_df = chronological_df.tail(28).copy()
    bad_str_df["temp"] = bad_str_df["temp"].astype(object)
    bad_str_df.iloc[0, bad_str_df.columns.get_loc("temp")] = "invalid_temp"
    with pytest.raises(ValueError, match="numeric values"):
        api.predict_daily(input_data=bad_str_df)

    inf_df = chronological_df.tail(28).copy()
    inf_df.iloc[0, inf_df.columns.get_loc("windspeed")] = np.inf
    with pytest.raises(ValueError, match="infinite values"):
        api.predict_daily(input_data=inf_df)

    with pytest.raises(ValueError, match="Invalid scenario_id"):
        api.predict_daily(scenario_id=99)

    with pytest.raises(ValueError, match="selection_split"):
        api.get_best_model(horizon="daily", selection_split="invalid")  # type: ignore[arg-type]

    weekly_bundle = api.load_best_model(horizon="weekly")
    with pytest.raises(ValueError, match="Horizon mismatch"):
        api.predict_daily(model_bundle=weekly_bundle)


def test_missing_or_corrupted_model_bundle_errors(tmp_path: Path) -> None:
    """Verify load_model_bundle raises clear errors for missing or corrupted bundle artifacts."""
    with pytest.raises(FileNotFoundError, match="directory not found"):
        load_model_bundle(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="metadata not found"):
        load_model_bundle(empty_dir)

    corrupt_meta_dir = tmp_path / "corrupt_meta"
    corrupt_meta_dir.mkdir()
    (corrupt_meta_dir / "metadata.json").write_text("{invalid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted metadata.json"):
        load_model_bundle(corrupt_meta_dir)

    src_bundle = Path("models/stacked_lstm/scenario_4_daily")

    missing_model = tmp_path / "missing_model"
    shutil.copytree(src_bundle, missing_model)
    (missing_model / "model.keras").unlink()
    with pytest.raises(FileNotFoundError, match="LSTM model artifact not found"):
        load_model_bundle(missing_model)

    missing_prep = tmp_path / "missing_prep"
    shutil.copytree(src_bundle, missing_prep)
    (missing_prep / "preprocessor.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="Preprocessor artifact not found"):
        load_model_bundle(missing_prep)

    missing_ts = tmp_path / "missing_ts"
    shutil.copytree(src_bundle, missing_ts)
    (missing_ts / "target_scaler.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="target_scaler.joblib"):
        load_model_bundle(missing_ts)
