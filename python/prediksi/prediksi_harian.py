"""Prediksi Harian (Daily Prediction): memprediksi jumlah penyewaan 1 hari berikutnya (cnt[t+1])."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd

from python.aplikasi.inference import run_horizon_inference


def predict_daily(
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Prediksi jumlah penyewaan sepeda 1 hari berikutnya (cnt[t+1]) pada skala asli.

    Secara default memilih model terbaik Daily berdasarkan Validation RMSE
    (Skenario 1 — LSTM Sederhana Tanpa PCA).
    """
    return run_horizon_inference(
        horizon="daily",
        input_data=input_data,
        scenario_id=scenario_id,
        model_bundle=model_bundle,
        selection_metric=selection_metric,
        selection_split=selection_split,
        config_path=config_path,
    )
