"""Integration tests verifying Streamlit UI service layer against python.aplikasi.api backend."""

from __future__ import annotations

import pandas as pd
import pytest

from python.aplikasi.ui_service import (
    SCENARIO_CATALOG,
    build_evaluation_table,
    build_simulation_window,
    format_scenario_label,
    get_dataset_overview,
    get_scenario_detail,
    get_validation_recommendations,
    min_required_rows_for_scenario,
    parse_uploaded_csv,
    run_horizon_prediction,
)


def test_ui_dataset_overview_loads_official_day_csv() -> None:
    """Verify UI dataset overview exposes validated UCI day.csv summary."""
    overview = get_dataset_overview()
    assert overview["row_count"] == 731
    assert overview["col_count"] == 16
    assert overview["total_missing"] == 0
    assert overview["hum_zero_anomaly"] == 1
    assert overview["date_min"] == "2011-01-01"
    assert overview["date_max"] == "2012-12-31"
    assert overview["validation"]["is_valid"] is True


@pytest.mark.parametrize("horizon", ["daily", "weekly"])
def test_ui_evaluation_table_covers_all_six_scenarios(horizon: str) -> None:
    """Verify UI evaluation tables contain all 6 scenarios with MinMaxScaler and both val/test metrics."""
    df_eval = build_evaluation_table(horizon=horizon)  # type: ignore[arg-type]
    assert len(df_eval) == 6
    assert sorted(df_eval["Skenario"].tolist()) == [1, 2, 3, 4, 5, 6]
    assert (df_eval["Scaler"] == "MinMaxScaler").all()
    for col in (
        "Val RMSE",
        "Test MSE",
        "Test RMSE",
        "Test MAE",
        "Test MAPE (%)",
        "Test sMAPE (%)",
        "Train Time (s)",
        "Testing Time (s)",
    ):
        assert col in df_eval.columns
        assert df_eval[col].notna().all()


def test_ui_recommendations_use_validation_split_only() -> None:
    """Verify UI best model recommendations select strictly via unbiased validation split."""
    recs = get_validation_recommendations()
    assert set(recs.keys()) == {"daily", "weekly"}
    for horizon in ("daily", "weekly"):
        rec = recs[horizon]
        assert rec["selection_split"] == "val"
        assert rec["selection_basis"] == "unbiased_validation_selection"
        assert rec["scenario_id"] in SCENARIO_CATALOG

        eval_df = build_evaluation_table(horizon=horizon)  # type: ignore[arg-type]
        expected_best_sid = int(eval_df.sort_values("Val RMSE").iloc[0]["Skenario"])
        assert rec["scenario_id"] == expected_best_sid


def test_ui_simulation_window_drops_leakage_and_applies_overrides() -> None:
    """Verify simulation window strips casual/registered/instant and applies last-day overrides."""
    overview = get_dataset_overview()
    df = overview["df"]
    sim_df = build_simulation_window(
        base_df=df,
        origin_date="2012-12-31",
        window_length=28,
        overrides={"temp": 0.45, "cnt": 3500.0},
    )
    assert len(sim_df) == 28
    assert "casual" not in sim_df.columns
    assert "registered" not in sim_df.columns
    assert "instant" not in sim_df.columns
    assert float(sim_df.iloc[-1]["temp"]) == pytest.approx(0.45)
    assert float(sim_df.iloc[-1]["cnt"]) == pytest.approx(3500.0)


def test_ui_invalid_inputs_and_csv_parsing_errors() -> None:
    """Verify invalid CSV uploads, short history windows, and bad scenario IDs raise clear errors."""
    with pytest.raises(ValueError, match="kosong"):
        parse_uploaded_csv(b"")

    with pytest.raises(ValueError, match="Invalid scenario_id"):
        min_required_rows_for_scenario(99)

    overview = get_dataset_overview()
    with pytest.raises(ValueError, match="minimal diperlukan"):
        build_simulation_window(
            base_df=overview["df"],
            origin_date="2011-01-05",
            window_length=28,
        )

    assert "Skenario 3" in format_scenario_label(3, "Simple LSTM", True)
    detail = get_scenario_detail("daily", 1)
    assert detail["scenario"]["scenario_id"] == 1


@pytest.mark.parametrize("horizon", ["daily", "weekly"])
@pytest.mark.parametrize("scenario_id", [1, 2, 3, 4, 5, 6])
def test_ui_prediction_works_for_all_6_scenarios_and_both_horizons(
    horizon: str,
    scenario_id: int,
) -> None:
    """End-to-end check that all 6 scenarios × 2 horizons execute cleanly via UI adapter."""
    overview = get_dataset_overview()
    min_rows = min_required_rows_for_scenario(scenario_id)
    sim_df = build_simulation_window(
        base_df=overview["df"],
        origin_date="2012-12-31",
        window_length=min_rows,
    )
    res = run_horizon_prediction(
        horizon=horizon,  # type: ignore[arg-type]
        scenario_id=scenario_id,
        input_data=sim_df,
    )
    assert res["scenario"]["scenario_id"] == scenario_id
    assert res["scenario"]["horizon"] == horizon
    assert res["preprocessing"]["scaler"] == "MinMaxScaler"
    assert len(res["predictions"]) == 1
    assert res["actual_vs_predicted"] is None
    pred_val = res["predictions"][0]["predicted_cnt"]
    assert pd.notna(pred_val)
    if horizon == "daily":
        assert pred_val > 0.0
    else:
        assert pred_val > 5000.0


def test_streamlit_app_renders_all_pages_without_exception() -> None:
    """Verify main.py boots, navigates all 4 pages, and executes prediction via Streamlit AppTest."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert "Bike Sharing Forecasting" in at.title[0].value

    # Navigate to Prediksi and trigger a live prediction
    at.sidebar.radio[0].set_value("Prediksi").run()
    assert not at.exception
    assert len(at.button) >= 1
    at.button[0].click().run()
    assert not at.exception
    assert any("Prediksi Harian" in s.value for s in at.success)

    # Navigate to Evaluasi Model and Rekomendasi Model Terbaik
    for page_name in ("Evaluasi Model", "Rekomendasi Model Terbaik"):
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception

