"""Adapter teruji yang menghubungkan aplikasi Streamlit (main.py) ke backend python.aplikasi.api."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from python.aplikasi import api

SCENARIO_CATALOG: dict[int, dict[str, Any]] = {
    1: {"model_name": "LSTM Sederhana", "model_family": "simple_lstm", "use_pca": False},
    2: {"model_name": "LSTM Bertingkat", "model_family": "stacked_lstm", "use_pca": False},
    3: {"model_name": "LSTM Sederhana", "model_family": "simple_lstm", "use_pca": True},
    4: {"model_name": "LSTM Bertingkat", "model_family": "stacked_lstm", "use_pca": True},
    5: {"model_name": "Random Forest Regression", "model_family": "random_forest", "use_pca": False},
    6: {"model_name": "Random Forest Regression", "model_family": "random_forest", "use_pca": True},
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "Simple LSTM": "LSTM Sederhana",
    "Stacked LSTM": "LSTM Bertingkat",
    "Random Forest Regressor": "Random Forest Regression",
}

SEASON_LABELS: dict[int, str] = {
    1: "1 - Spring (Semi)",
    2: "2 - Summer (Panas)",
    3: "3 - Fall (Gugur)",
    4: "4 - Winter (Dingin)",
}

WEATHERSIT_LABELS: dict[int, str] = {
    1: "1 - Cerah / Berawan Sebagian",
    2: "2 - Berkabut / Mendung",
    3: "3 - Hujan Ringan / Salju Ringan",
    4: "4 - Cuaca Ekstrem",
}


def display_model_name(raw_name: str) -> str:
    """Konversi nama model internal metadata menjadi nama akademik Indonesia yang konsisten."""
    return MODEL_DISPLAY_NAMES.get(raw_name, raw_name)


def format_scenario_label(scenario_id: int, model_name: str, use_pca: bool) -> str:
    """Format label pilihan skenario yang jelas dan deskriptif."""
    pca_tag = "Dengan PCA" if use_pca else "Tanpa PCA"
    return f"Skenario {scenario_id} — {display_model_name(model_name)} ({pca_tag})"


def get_dataset_overview(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Muat dan validasi dataset harian UCI resmi secara read-only."""
    df = api.load_dataset(
        granularity="daily",
        config_path=config_path,
        parse_dates=True,
        sort_chronologically=True,
    )
    validation = api.validate_dataset(df)
    return {
        "df": df,
        "validation": validation,
        "row_count": int(len(df)),
        "col_count": int(df.shape[1]),
        "date_min": str(validation["temporal"]["min_date"]),
        "date_max": str(validation["temporal"]["max_date"]),
        "total_missing": int(validation["missing_values"]["total_missing"]),
        "hum_zero_anomaly": int(validation["values"]["domain_anomalies"].get("hum_exact_zero", 0)),
        "target_stats": validation["target"],
    }


def build_evaluation_table(
    horizon: Literal["daily", "weekly"],
    config_path: str | Path = "configs/default.yaml",
) -> pd.DataFrame:
    """Bangun tabel perbandingan 6 skenario dengan pemisahan Validation dan Test metrics."""
    eval_data = api.get_evaluation_results(horizon=horizon, config_path=config_path)
    rows: list[dict[str, Any]] = []
    for item in sorted(eval_data["scenarios"], key=lambda s: int(s["scenario"]["scenario_id"])):
        sc = item["scenario"]
        model = item["model"]
        prep = item["preprocessing"]
        m_val = item["split_metrics"]["val"]
        m_test = item["metrics"]
        m_disp = display_model_name(str(model["name"]))
        rows.append(
            {
                "Skenario": int(sc["scenario_id"]),
                "Label": format_scenario_label(int(sc["scenario_id"]), m_disp, bool(sc["use_pca"])),
                "Model": m_disp,
                "PCA": "Ya" if bool(sc["use_pca"]) else "Tidak",
                "Use_PCA": bool(sc["use_pca"]),
                "Scaler": str(prep.get("scaler", "MinMaxScaler")),
                "Fitur": int(prep["n_features_after_pca"]),
                "Val MSE": float(m_val["mse"]),
                "Val RMSE": float(m_val["rmse"]),
                "Val MAE": float(m_val["mae"]),
                "Val MAPE (%)": float(m_val["mape"]) if m_val.get("mape") is not None else float("nan"),
                "Test MSE": float(m_test["mse"]),
                "Test RMSE": float(m_test["rmse"]),
                "Test MAE": float(m_test["mae"]),
                "Test MAPE (%)": float(m_test["mape"]) if m_test.get("mape") is not None else float("nan"),
                "Test sMAPE (%)": float(m_test["smape"]),
                "Train Time (s)": float(m_test["train_time_sec"]),
                "Testing Time (s)": float(m_test["inference_time_sec"]),
                "Best Hyperparameters": str(model.get("hyperparameters", {})),
            }
        )
    return pd.DataFrame(rows)


def get_validation_recommendations(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, dict[str, Any]]:
    """Ambil rekomendasi model terbaik secara terpisah untuk Daily dan Weekly berbasis Validation RMSE."""
    daily_best = api.get_best_model(
        horizon="daily",
        selection_metric="rmse",
        selection_split="val",
        config_path=config_path,
    )
    weekly_best = api.get_best_model(
        horizon="weekly",
        selection_metric="rmse",
        selection_split="val",
        config_path=config_path,
    )
    return {"daily": daily_best, "weekly": weekly_best}


def get_scenario_detail(
    horizon: Literal["daily", "weekly"],
    scenario_id: int,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Ambil metadata evaluasi dan preprocessing lengkap untuk satu skenario."""
    eval_data = api.get_evaluation_results(
        horizon=horizon,
        scenario_id=scenario_id,
        config_path=config_path,
    )
    if not eval_data["scenarios"]:
        raise ValueError(f"Scenario {scenario_id} ({horizon}) not found in evaluation results.")
    return eval_data["scenarios"][0]


def min_required_rows_for_scenario(scenario_id: int) -> int:
    """Kembalikan jumlah minimal baris historis kronologis untuk inferensi (28 LSTM, 15 RF)."""
    if scenario_id not in SCENARIO_CATALOG:
        raise ValueError(f"Invalid scenario_id={scenario_id}. Expected 1..6.")
    family = SCENARIO_CATALOG[scenario_id]["model_family"]
    return 15 if family == "random_forest" else 28


def build_simulation_window(
    base_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    window_length: int = 35,
    overrides: dict[str, float | int] | None = None,
) -> pd.DataFrame:
    """Ambil jendela historis berakhir di origin_date, buang kolom leakage, dan terapkan override opsional."""
    work = base_df.copy()
    work["dteday"] = pd.to_datetime(work["dteday"])
    work = work.sort_values("dteday", kind="mergesort").reset_index(drop=True)

    target_dt = pd.to_datetime(origin_date)
    upto = work[work["dteday"] <= target_dt].copy()
    if len(upto) < window_length:
        raise ValueError(
            f"Tanggal origin {target_dt.strftime('%Y-%m-%d')} hanya memiliki {len(upto)} "
            f"baris historis; minimal diperlukan {window_length} baris kronologis."
        )

    window_df = upto.tail(window_length).reset_index(drop=True)
    for leak_col in ("instant", "casual", "registered"):
        if leak_col in window_df.columns:
            window_df = window_df.drop(columns=[leak_col])

    if overrides:
        last_idx = len(window_df) - 1
        for col, val in overrides.items():
            if col in window_df.columns:
                window_df.loc[last_idx, col] = val

    return window_df


def parse_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse file CSV unggahan pengguna menjadi DataFrame secara aman."""
    if not file_bytes:
        raise ValueError("File CSV yang diunggah kosong.")
    try:
        df = pd.read_csv(BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Gagal membaca file CSV: {exc}") from exc
    if df.empty:
        raise ValueError("File CSV tidak memiliki baris data.")
    return df


def get_pca_variance_summary(
    summary_path: str | Path = "reports/preprocessing_summary.json",
) -> dict[str, Any]:
    """Baca metadata explained variance PCA dari preprocessing_summary.json."""
    path = Path(summary_path)
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing summary not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    prep = payload["variants"]["daily_pca"]["preprocessing"]
    return {
        "scaler": prep.get("scaler", "MinMaxScaler"),
        "n_features_before_pca": int(prep["n_features_before_pca"]),
        "n_features_after_pca": int(prep["n_features_after_pca"]),
        "pca_n_components": int(prep["pca_n_components"]),
        "pca_variance_threshold": float(prep["pca_variance_threshold"]),
        "pca_cumulative_explained_variance": float(prep["pca_cumulative_explained_variance"]),
        "pca_explained_variance_ratio": [float(v) for v in prep["pca_explained_variance_ratio"]],
        "split_boundaries": payload["split_boundaries"],
    }


def get_saved_actual_vs_predicted(
    horizon: Literal["daily", "weekly"],
    scenario_id: int,
) -> pd.DataFrame:
    """Muat actual_vs_predicted.json tersimpan untuk visualisasi cepat halaman Evaluasi Model."""
    if scenario_id not in SCENARIO_CATALOG:
        raise ValueError(f"Invalid scenario_id={scenario_id}. Expected 1..6.")
    family = SCENARIO_CATALOG[scenario_id]["model_family"]
    avp_path = Path("models") / family / f"scenario_{scenario_id}_{horizon}" / "actual_vs_predicted.json"
    if not avp_path.is_file():
        raise FileNotFoundError(f"Actual vs predicted file not found: {avp_path}")
    with avp_path.open("r", encoding="utf-8") as fh:
        records = json.load(fh)
    df = pd.DataFrame(records)
    df["target_start_date"] = pd.to_datetime(df["target_start_date"])
    return df


def run_horizon_prediction(
    horizon: Literal["daily", "weekly"],
    scenario_id: int,
    input_data: pd.DataFrame | None = None,
    model_bundle: dict[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Eksekusi prediksi Daily atau Weekly melalui facade python.aplikasi.api."""
    if horizon == "daily":
        return api.predict_daily(
            input_data=input_data,
            scenario_id=None if model_bundle is not None else scenario_id,
            model_bundle=model_bundle,
            config_path=config_path,
        )
    if horizon == "weekly":
        return api.predict_weekly(
            input_data=input_data,
            scenario_id=None if model_bundle is not None else scenario_id,
            model_bundle=model_bundle,
            config_path=config_path,
        )
    raise ValueError(f"Unsupported horizon: {horizon!r}")
