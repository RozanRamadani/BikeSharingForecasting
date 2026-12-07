"""Penanganan missing value bebas data leakage (masking hum==0.0 & imputer train-only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def masking_anomali_kelembapan(
    df: pd.DataFrame,
    hum_col: str = "hum",
) -> tuple[pd.DataFrame, int]:
    """Tandai nilai anomali hum == 0.0 sebagai NaN pada salinan DataFrame tanpa mengubah data mentah.

    Nilai NaN selanjutnya akan diimputasi menggunakan median dari data Inner Train saja
    melalui ``SimpleImputer`` agar bebas data leakage.
    """
    work = df.copy()
    if hum_col not in work.columns:
        return work, 0
    zero_mask = work[hum_col].astype(float) == 0.0
    masked_count = int(zero_mask.sum())
    if masked_count > 0:
        work.loc[zero_mask, hum_col] = np.nan
    return work, masked_count


def buat_imputer_numerik(strategy: str = "median") -> SimpleImputer:
    """Buat imputer untuk fitur numerik (di-fit khusus pada data Inner Train)."""
    return SimpleImputer(strategy=strategy)


def buat_imputer_kategorikal() -> SimpleImputer:
    """Buat imputer modus (most_frequent) untuk fitur kategorikal (di-fit pada Inner Train)."""
    return SimpleImputer(strategy="most_frequent")
