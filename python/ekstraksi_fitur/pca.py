"""Ekstraksi fitur Principal Component Analysis (PCA) setelah MinMaxScaler (train-only)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA


def buat_model_pca(
    variance_threshold: float = 0.95,
    svd_solver: str = "full",
    random_seed: int = 42,
) -> PCA:
    """Buat objek PCA scikit-learn sesuai konfigurasi modul UAS (threshold 95%).

    PCA selalu diterapkan setelah MinMaxScaler dan di-fit hanya pada data Inner Train.
    """
    return PCA(
        n_components=float(variance_threshold),
        svd_solver=svd_solver,
        random_state=int(random_seed),
    )


def ringkasan_pca(pca: PCA | None, variance_threshold: float = 0.95) -> dict[str, Any]:
    """Ekstrak metadata jumlah komponen dan explained variance ratio dari objek PCA ter-fit."""
    if pca is None:
        return {
            "pca_enabled": False,
            "pca_variance_threshold": None,
            "pca_n_components": None,
            "pca_explained_variance_ratio": None,
            "pca_cumulative_explained_variance": None,
        }
    ratios = [float(r) for r in pca.explained_variance_ratio_]
    return {
        "pca_enabled": True,
        "pca_variance_threshold": float(variance_threshold),
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_ratio": ratios,
        "pca_cumulative_explained_variance": float(np.sum(ratios)),
    }
