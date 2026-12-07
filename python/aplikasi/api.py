"""Facade integrasi backend publik (python.aplikasi.api) sesuai docs/BACKEND_CONTRACT.md."""

from __future__ import annotations

from python.evaluasi.evaluasi_skenario import (
    get_best_model,
    get_evaluation_results,
    load_best_model,
    run_experiments,
)
from python.prediksi.prediksi_harian import predict_daily
from python.prediksi.prediksi_mingguan import predict_weekly
from python.preprocessing_data.muat_dataset import load_dataset
from python.preprocessing_data.pipeline_preprocessing import preprocess_data
from python.preprocessing_data.validasi_data import validate_dataset

__all__ = [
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
