"""Pembagian data deret waktu secara kronologis ketat 80% Training / 20% Testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    """Batas indeks dan tanggal untuk pembagian kronologis train/validation/test."""

    total_rows: int
    train_inner_start_idx: int
    train_inner_end_idx: int
    val_start_idx: int
    val_end_idx: int
    train_outer_end_idx: int
    test_start_idx: int
    test_end_idx: int
    train_inner_start_date: str
    train_inner_end_date: str
    val_start_date: str
    val_end_date: str
    train_outer_end_date: str
    test_start_date: str
    test_end_date: str

    def to_dict(self) -> dict[str, Any]:
        """Serialisasi batas split menjadi dictionary JSON-compatible."""
        return {
            "total_rows": self.total_rows,
            "train_outer": {
                "start_idx": self.train_inner_start_idx,
                "end_idx": self.train_outer_end_idx,
                "rows": self.train_outer_end_idx - self.train_inner_start_idx + 1,
                "start_date": self.train_inner_start_date,
                "end_date": self.train_outer_end_date,
            },
            "train_inner": {
                "start_idx": self.train_inner_start_idx,
                "end_idx": self.train_inner_end_idx,
                "rows": self.train_inner_end_idx - self.train_inner_start_idx + 1,
                "start_date": self.train_inner_start_date,
                "end_date": self.train_inner_end_date,
            },
            "validation": {
                "start_idx": self.val_start_idx,
                "end_idx": self.val_end_idx,
                "rows": self.val_end_idx - self.val_start_idx + 1,
                "start_date": self.val_start_date,
                "end_date": self.val_end_date,
            },
            "test": {
                "start_idx": self.test_start_idx,
                "end_idx": self.test_end_idx,
                "rows": self.test_end_idx - self.test_start_idx + 1,
                "start_date": self.test_start_date,
                "end_date": self.test_end_date,
            },
        }


def compute_chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    validation_ratio_of_train: float = 0.2,
    date_col: str = "dteday",
) -> SplitBoundaries:
    """Hitung batas pembagian kronologis 80/20 (outer train/test) serta inner-train/val."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if date_col not in df.columns:
        raise ValueError(f"Date column {date_col!r} not found in DataFrame.")

    dates = pd.to_datetime(df[date_col], errors="raise").reset_index(drop=True)
    if not dates.is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted chronologically prior to splitting.")

    n_rows = len(dates)
    test_start_idx = int(n_rows * train_ratio)
    val_start_idx = int(test_start_idx * (1.0 - validation_ratio_of_train))

    if val_start_idx <= 0 or test_start_idx <= val_start_idx or test_start_idx >= n_rows:
        raise ValueError(
            f"Invalid chronological split indices for n={n_rows}: "
            f"val_start={val_start_idx}, test_start={test_start_idx}."
        )

    return SplitBoundaries(
        total_rows=n_rows,
        train_inner_start_idx=0,
        train_inner_end_idx=val_start_idx - 1,
        val_start_idx=val_start_idx,
        val_end_idx=test_start_idx - 1,
        train_outer_end_idx=test_start_idx - 1,
        test_start_idx=test_start_idx,
        test_end_idx=n_rows - 1,
        train_inner_start_date=dates.iloc[0].strftime("%Y-%m-%d"),
        train_inner_end_date=dates.iloc[val_start_idx - 1].strftime("%Y-%m-%d"),
        val_start_date=dates.iloc[val_start_idx].strftime("%Y-%m-%d"),
        val_end_date=dates.iloc[test_start_idx - 1].strftime("%Y-%m-%d"),
        train_outer_end_date=dates.iloc[test_start_idx - 1].strftime("%Y-%m-%d"),
        test_start_date=dates.iloc[test_start_idx].strftime("%Y-%m-%d"),
        test_end_date=dates.iloc[n_rows - 1].strftime("%Y-%m-%d"),
    )


def compute_horizon_origin_indices(
    boundaries: SplitBoundaries,
    horizon_steps: int,
    first_valid_feature_idx: int,
    window_size: int,
) -> dict[str, np.ndarray]:
    """Hitung indeks origin prediksi t untuk train, val, dan test tanpa target overlap."""
    if horizon_steps < 1 or window_size < 1 or first_valid_feature_idx < 0:
        raise ValueError("horizon_steps, window_size must be >= 1 and first_valid_feature_idx >= 0.")

    first_origin_train = first_valid_feature_idx + window_size - 1
    last_origin_train = boundaries.val_start_idx - 1 - horizon_steps

    first_origin_val = max(first_origin_train, boundaries.val_start_idx - 1)
    last_origin_val = boundaries.test_start_idx - 1 - horizon_steps

    first_origin_test = max(first_origin_train, boundaries.test_start_idx - 1)
    last_origin_test = boundaries.total_rows - 1 - horizon_steps

    train_origins = np.arange(first_origin_train, last_origin_train + 1, dtype=np.int64)
    val_origins = np.arange(first_origin_val, last_origin_val + 1, dtype=np.int64)
    test_origins = np.arange(first_origin_test, last_origin_test + 1, dtype=np.int64)

    if len(train_origins) == 0 or len(val_origins) == 0 or len(test_origins) == 0:
        raise ValueError(
            f"Empty origin indices detected: train={len(train_origins)}, "
            f"val={len(val_origins)}, test={len(test_origins)}."
        )

    return {
        "train": train_origins,
        "val": val_origins,
        "test": test_origins,
    }
