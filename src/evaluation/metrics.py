"""Regression metrics and overfitting diagnostics in original target scale."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute MSE, RMSE, MAE, MAPE, and sMAPE on original ``cnt`` scale.

    Zero actual values are masked out for MAPE (with the excluded count logged)
    so division by zero never yields ``inf`` or ``nan``. For sMAPE, pairs where
    both ``|y_true| == 0`` and ``|y_pred| == 0`` contribute ``0.0``.

    Args:
        y_true: 1D ground-truth target array.
        y_pred: 1D predicted target array.

    Returns:
        Dictionary containing ``mse``, ``rmse``, ``mae``, ``mape``, ``smape``,
        ``n_samples``, and ``zero_actual_excluded_count``.

    Raises:
        ValueError: If inputs are empty, mismatched in shape, or non-finite.
    """
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if actual.size == 0 or pred.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if actual.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true={actual.shape}, y_pred={pred.shape}.")
    if not (np.isfinite(actual).all() and np.isfinite(pred).all()):
        raise ValueError("Inputs contain non-finite (NaN/inf) values.")

    errors = actual - pred
    abs_errors = np.abs(errors)
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_errors))

    non_zero_mask = actual != 0.0
    zero_excluded = int((~non_zero_mask).sum())
    if np.any(non_zero_mask):
        mape = float(np.mean(abs_errors[non_zero_mask] / np.abs(actual[non_zero_mask])) * 100.0)
    else:
        mape = None

    denom = np.abs(actual) + np.abs(pred)
    smape_terms = np.where(denom == 0.0, 0.0, (2.0 * abs_errors) / np.where(denom == 0.0, 1.0, denom))
    smape = float(np.mean(smape_terms) * 100.0)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "smape": smape,
        "n_samples": int(actual.size),
        "zero_actual_excluded_count": zero_excluded,
    }


def compute_overfitting_summary(
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
) -> dict[str, float]:
    """Compute RMSE generalization gaps across train, validation, and test splits."""
    train_rmse = float(train_metrics["rmse"])
    val_rmse = float(val_metrics["rmse"])
    test_rmse = float(test_metrics["rmse"])

    denom = train_rmse if train_rmse > 0.0 else 1.0
    return {
        "val_to_train_rmse_ratio": float(val_rmse / denom),
        "test_to_train_rmse_ratio": float(test_rmse / denom),
        "val_minus_train_rmse": float(val_rmse - train_rmse),
        "test_minus_val_rmse": float(test_rmse - val_rmse),
    }
