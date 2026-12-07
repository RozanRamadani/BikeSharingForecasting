"""Public backend integration facade aligned with docs/BACKEND_CONTRACT.md.

Exposes all nine documented backend integration functions for external
frontend consumers without requiring knowledge of internal training pipelines.
"""

from __future__ import annotations

from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.inference import predict_daily, predict_weekly
from src.pipelines.experiment_runner import (
    get_best_model,
    get_evaluation_results,
    load_best_model,
    run_experiments,
)
from src.preprocessing.pipeline import preprocess_data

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
