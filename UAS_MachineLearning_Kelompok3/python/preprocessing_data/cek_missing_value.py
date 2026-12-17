"""Pemeriksaan missing value eksplisit (NaN) dan anomali domain (hum == 0.0)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def periksa_missing_value(df: pd.DataFrame) -> dict[str, Any]:
    """Hitung jumlah missing value (NaN) per kolom dan total pada DataFrame."""
    missing_per_col = {str(col): int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_per_col.values()))
    return {
        "total_missing": total_missing,
        "missing_per_column": missing_per_col,
        "columns_with_missing": {k: v for k, v in missing_per_col.items() if v > 0},
    }


def deteksi_anomali_kelembapan(df: pd.DataFrame, hum_col: str = "hum") -> dict[str, Any]:
    """Deteksi nilai ekstrem tidak wajar hum == 0.0 (sensor dropout) secara read-only."""
    if hum_col not in df.columns:
        return {"zero_humidity_count": 0, "dates": []}
    mask = df[hum_col].astype(float) == 0.0
    dates: list[str] = []
    if "dteday" in df.columns and mask.any():
        dates = pd.to_datetime(df.loc[mask, "dteday"]).dt.strftime("%Y-%m-%d").tolist()
    return {
        "zero_humidity_count": int(mask.sum()),
        "dates": dates,
    }
