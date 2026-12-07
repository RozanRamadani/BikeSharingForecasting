"""Time-series target generation and sequence/tabular feature constructors."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def generate_daily_targets(cnt: np.ndarray, origin_indices: np.ndarray) -> np.ndarray:
    """Generate 1-day-ahead targets ``cnt[t + 1]`` for each origin ``t``.

    Args:
        cnt: 1D chronological array of daily rental counts.
        origin_indices: 1D integer array of forecast origin indices ``t``.

    Returns:
        1D ``np.float64`` array of shape ``(len(origin_indices),)``.
    """
    cnt_arr = np.asarray(cnt, dtype=np.float64)
    origins = np.asarray(origin_indices, dtype=np.int64)
    if origins.size == 0:
        return np.empty((0,), dtype=np.float64)
    if int(origins.max()) + 1 >= len(cnt_arr):
        raise ValueError("Daily target index exceeds available series length.")
    return cnt_arr[origins + 1].copy()


def generate_weekly_targets(cnt: np.ndarray, origin_indices: np.ndarray) -> np.ndarray:
    """Generate 7-day cumulative targets ``sum(cnt[t + 1 : t + 8])`` for each origin ``t``.

    Args:
        cnt: 1D chronological array of daily rental counts.
        origin_indices: 1D integer array of forecast origin indices ``t``.

    Returns:
        1D ``np.float64`` array of total 7-day rental counts with shape
        ``(len(origin_indices),)``.
    """
    cnt_arr = np.asarray(cnt, dtype=np.float64)
    origins = np.asarray(origin_indices, dtype=np.int64)
    if origins.size == 0:
        return np.empty((0,), dtype=np.float64)
    if int(origins.max()) + 7 >= len(cnt_arr):
        raise ValueError("Weekly target window [t+1:t+8] exceeds available series length.")
    return np.array(
        [float(cnt_arr[idx + 1 : idx + 8].sum()) for idx in origins],
        dtype=np.float64,
    )


def generate_horizon_targets(
    cnt: np.ndarray,
    dates: pd.Series,
    origin_indices: np.ndarray,
    horizon: Literal["daily", "weekly"],
) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Generate horizon targets alongside exact origin and target date metadata.

    Args:
        cnt: 1D chronological array of daily rental counts.
        dates: Chronologically ordered date series aligned with ``cnt``.
        origin_indices: Forecast origin indices ``t``.
        horizon: ``"daily"`` (``cnt[t+1]``) or ``"weekly"`` (``sum(cnt[t+1:t+8])``).

    Returns:
        Tuple ``(targets, date_records)`` where each record in ``date_records``
        holds ``origin_date``, ``target_start_date``, and ``target_end_date``.
    """
    parsed_dates = pd.to_datetime(dates).reset_index(drop=True)
    if horizon == "daily":
        targets = generate_daily_targets(cnt, origin_indices)
        step_end = 1
    elif horizon == "weekly":
        targets = generate_weekly_targets(cnt, origin_indices)
        step_end = 7
    else:
        raise ValueError(f"Unsupported horizon {horizon!r}. Expected 'daily' or 'weekly'.")

    records: list[dict[str, str]] = [
        {
            "origin_date": parsed_dates.iloc[int(idx)].strftime("%Y-%m-%d"),
            "target_start_date": parsed_dates.iloc[int(idx) + 1].strftime("%Y-%m-%d"),
            "target_end_date": parsed_dates.iloc[int(idx) + step_end].strftime("%Y-%m-%d"),
        }
        for idx in origin_indices
    ]
    return targets, records


def build_lstm_sequences(
    feature_matrix: np.ndarray,
    origin_indices: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Build 3D causal LSTM input sequences ``(n_samples, window_size, n_features)``.

    For each origin ``t``, slices rows ``[t - window_size + 1 : t + 1]`` from the
    already-transformed feature matrix aligned to ``0..N-1``.

    Args:
        feature_matrix: 2D array of shape ``(N, n_features)``.
        origin_indices: 1D integer array of forecast origins ``t``.
        window_size: Lookback window length ``L``.

    Returns:
        3D ``np.float64`` array of shape ``(len(origin_indices), window_size, n_features)``.
    """
    mat = np.asarray(feature_matrix, dtype=np.float64)
    origins = np.asarray(origin_indices, dtype=np.int64)
    if mat.ndim != 2:
        raise ValueError(f"feature_matrix must be 2D, got shape {mat.shape}.")
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")
    if origins.size == 0:
        return np.empty((0, window_size, mat.shape[1]), dtype=np.float64)
    if int(origins.min()) - window_size + 1 < 0:
        raise ValueError(
            f"Minimum origin {int(origins.min())} insufficient for window_size={window_size}."
        )

    sequences = np.stack(
        [mat[idx - window_size + 1 : idx + 1] for idx in origins],
        axis=0,
    ).astype(np.float64)

    if not np.isfinite(sequences).all():
        raise ValueError("Generated LSTM sequences contain non-finite (NaN/inf) values.")
    return sequences


def build_rf_tabular_features(
    feature_matrix: np.ndarray,
    origin_indices: np.ndarray,
) -> np.ndarray:
    """Extract 2D tabular feature rows at each forecast origin ``t`` for Random Forest.

    Because the engineered features at origin ``t`` already incorporate causal
    target lags (``t, t-1, t-7, t-14``) and rolling means (7d, 14d), selecting
    row ``t`` aligns Random Forest samples identically to LSTM origins and targets.

    Args:
        feature_matrix: 2D array of shape ``(N, n_features)``.
        origin_indices: 1D integer array of forecast origins ``t``.

    Returns:
        2D ``np.float64`` array of shape ``(len(origin_indices), n_features)``.
    """
    mat = np.asarray(feature_matrix, dtype=np.float64)
    origins = np.asarray(origin_indices, dtype=np.int64)
    if mat.ndim != 2:
        raise ValueError(f"feature_matrix must be 2D, got shape {mat.shape}.")
    tabular = mat[origins].astype(np.float64).copy()
    if not np.isfinite(tabular).all():
        raise ValueError("Generated Random Forest tabular features contain non-finite values.")
    return tabular
