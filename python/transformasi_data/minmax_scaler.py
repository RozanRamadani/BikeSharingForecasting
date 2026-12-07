"""Transformasi fitur dan target berbasis MinMaxScaler (train-only) dengan dukungan PCA."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from python.ekstraksi_fitur.pca import buat_model_pca, ringkasan_pca
from python.preprocessing_data.handling_missing_value import (
    buat_imputer_kategorikal,
    buat_imputer_numerik,
)

logger = logging.getLogger(__name__)


class FeaturePreprocessor:
    """Pipeline transformasi bebas leakage yang di-fit eksklusif pada data Inner Train.

    Alur sesuai modul UAS:
    1. Imputasi missing value (median numerik / modus kategorikal, train-only).
    2. OneHotEncoder untuk fitur kategorikal (season, weathersit).
    3. Normalisasi MinMaxScaler(0, 1) pada seluruh fitur terkodekan.
    4. Opsional: ekstraksi fitur PCA (threshold 95% varians) pada Skenario 3, 4, dan 6.
    """

    def __init__(
        self,
        categorical_columns: tuple[str, ...] = ("season", "weathersit"),
        imputation_strategy: str = "median",
        scaler_type: str = "MinMaxScaler",
        use_pca: bool = False,
        pca_variance_threshold: float = 0.95,
        pca_svd_solver: str = "full",
        random_seed: int = 42,
    ) -> None:
        if scaler_type != "MinMaxScaler":
            raise ValueError(
                f"Unsupported scaler_type={scaler_type!r}. UAS module mandates 'MinMaxScaler'."
            )
        self.categorical_columns = tuple(categorical_columns)
        self.imputation_strategy = imputation_strategy
        self.scaler_type = scaler_type
        self.use_pca = bool(use_pca)
        self.pca_variance_threshold = float(pca_variance_threshold)
        self.pca_svd_solver = pca_svd_solver
        self.random_seed = int(random_seed)

        self.input_columns: list[str] = []
        self.numeric_columns: list[str] = []
        self.active_categorical_columns: list[str] = []
        self.encoded_feature_names: list[str] = []
        self.column_transformer: ColumnTransformer | None = None
        self.pca: PCA | None = None
        self.is_fitted: bool = False

    def fit(self, x_train_valid: pd.DataFrame) -> FeaturePreprocessor:
        """Fit imputer, OneHotEncoder, MinMaxScaler, dan PCA (jika aktif) hanya pada Inner Train."""
        if x_train_valid.empty:
            raise ValueError("Cannot fit FeaturePreprocessor on an empty DataFrame.")

        self.input_columns = [str(c) for c in x_train_valid.columns]
        self.active_categorical_columns = [
            c for c in self.categorical_columns if c in self.input_columns
        ]
        self.numeric_columns = [
            c for c in self.input_columns if c not in self.active_categorical_columns
        ]

        numeric_pipe = Pipeline(
            steps=[
                ("imputer", buat_imputer_numerik(self.imputation_strategy)),
                ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
            ]
        )

        transformers: list[tuple[str, Pipeline, list[str]]] = [
            ("num", numeric_pipe, self.numeric_columns)
        ]

        if self.active_categorical_columns:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", buat_imputer_kategorikal()),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
                ]
            )
            transformers.append(("cat", cat_pipe, self.active_categorical_columns))

        self.column_transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

        x_scaled: np.ndarray = self.column_transformer.fit_transform(x_train_valid)
        self.encoded_feature_names = [
            str(name) for name in self.column_transformer.get_feature_names_out()
        ]

        if self.use_pca:
            self.pca = buat_model_pca(
                variance_threshold=self.pca_variance_threshold,
                svd_solver=self.pca_svd_solver,
                random_seed=self.random_seed,
            )
            self.pca.fit(x_scaled)
        else:
            self.pca = None

        self.is_fitted = True
        logger.info(
            "Fitted FeaturePreprocessor (use_pca=%s, encoded_dims=%d, output_dims=%d)",
            self.use_pca,
            len(self.encoded_feature_names),
            self.n_output_features,
        )
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        """Transformasi fitur menggunakan transformer hasil fitting Inner Train."""
        if not self.is_fitted or self.column_transformer is None:
            raise RuntimeError("FeaturePreprocessor must be fitted before calling transform().")

        missing_cols = [c for c in self.input_columns if c not in x.columns]
        if missing_cols:
            raise ValueError(f"Missing expected input feature columns: {missing_cols}")

        x_ordered = x[self.input_columns]
        x_scaled: np.ndarray = self.column_transformer.transform(x_ordered)
        if self.use_pca and self.pca is not None:
            return np.asarray(self.pca.transform(x_scaled), dtype=np.float64)
        return np.asarray(x_scaled, dtype=np.float64)

    def fit_transform(self, x_train_valid: pd.DataFrame) -> np.ndarray:
        """Fit pada data training lalu kembalikan matriks tertransformasi."""
        self.fit(x_train_valid)
        return self.transform(x_train_valid)

    @property
    def n_output_features(self) -> int:
        """Dimensi fitur keluaran setelah PCA opsional."""
        if not self.is_fitted:
            return 0
        if self.use_pca and self.pca is not None:
            return int(self.pca.n_components_)
        return len(self.encoded_feature_names)

    def get_metadata(self) -> dict[str, Any]:
        """Kembalikan metadata lengkap imputasi, MinMaxScaler, dan PCA."""
        if not self.is_fitted or self.column_transformer is None:
            raise RuntimeError("FeaturePreprocessor is not fitted yet.")

        num_scaler: MinMaxScaler = self.column_transformer.named_transformers_["num"].named_steps["scaler"]
        num_imputer: SimpleImputer = self.column_transformer.named_transformers_["num"].named_steps["imputer"]

        pca_meta = ringkasan_pca(
            self.pca if self.use_pca else None,
            variance_threshold=self.pca_variance_threshold,
        )

        return {
            "scaler": self.scaler_type,
            "scaler_feature_range": [float(num_scaler.feature_range[0]), float(num_scaler.feature_range[1])],
            "imputation_strategy": self.imputation_strategy,
            "input_columns": self.input_columns,
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.active_categorical_columns,
            "encoded_feature_names": self.encoded_feature_names,
            "n_features_before_pca": len(self.encoded_feature_names),
            "n_features_after_pca": self.n_output_features,
            "numeric_imputer_statistics": {
                col: float(val) for col, val in zip(self.numeric_columns, num_imputer.statistics_)
            },
            "numeric_scaler_data_min": {
                col: float(val) for col, val in zip(self.numeric_columns, num_scaler.data_min_)
            },
            "numeric_scaler_data_max": {
                col: float(val) for col, val in zip(self.numeric_columns, num_scaler.data_max_)
            },
            "numeric_scaler_scale": {
                col: float(val) for col, val in zip(self.numeric_columns, num_scaler.scale_)
            },
            "numeric_scaler_min": {
                col: float(val) for col, val in zip(self.numeric_columns, num_scaler.min_)
            },
            **pca_meta,
        }

    def save(self, path: str | Path) -> Path:
        """Simpan objek FeaturePreprocessor ter-fit via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted FeaturePreprocessor.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        logger.info("Saved FeaturePreprocessor artifact to %s", out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> FeaturePreprocessor:
        """Muat objek FeaturePreprocessor terpersistensi via joblib."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Preprocessor artifact not found: {in_path}")
        loaded = joblib.load(in_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FeaturePreprocessor in {in_path}, got {type(loaded)!r}.")
        return loaded


class TargetScaler:
    """Pembungkus MinMaxScaler(clip=False) untuk target regresi 1D (khusus model LSTM).

    Di-fit eksklusif pada y_train; hasil prediksi di-inverse_transform ke skala asli cnt.
    """

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self._scaler = MinMaxScaler(feature_range=feature_range, clip=False)
        self.is_fitted: bool = False

    def fit(self, y_train: np.ndarray) -> TargetScaler:
        """Fit MinMaxScaler strictly pada target 1D data pelatihan."""
        arr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        if arr.size == 0:
            raise ValueError("Cannot fit TargetScaler on empty array.")
        self._scaler.fit(arr)
        self.is_fitted = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Transformasi target 1D ke skala Min-Max."""
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted before transform().")
        arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        return self._scaler.transform(arr).reshape(-1)

    def fit_transform(self, y_train: np.ndarray) -> np.ndarray:
        """Fit pada y_train dan kembalikan target tertransformasi."""
        return self.fit(y_train).transform(y_train)

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        """Kembalikan prediksi skala Min-Max ke satuan asli jumlah penyewaan cnt."""
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted before inverse_transform().")
        arr = np.asarray(y_scaled, dtype=np.float64).reshape(-1, 1)
        return self._scaler.inverse_transform(arr).reshape(-1)

    def get_metadata(self) -> dict[str, Any]:
        """Kembalikan statistik MinMaxScaler target."""
        if not self.is_fitted:
            raise RuntimeError("TargetScaler is not fitted.")
        return {
            "method": "MinMaxScaler",
            "feature_range": [
                float(self._scaler.feature_range[0]),
                float(self._scaler.feature_range[1]),
            ],
            "data_min": float(self._scaler.data_min_[0]),
            "data_max": float(self._scaler.data_max_[0]),
            "data_range": float(self._scaler.data_range_[0]),
            "scale": float(self._scaler.scale_[0]),
            "min": float(self._scaler.min_[0]),
        }

    def save(self, path: str | Path) -> Path:
        """Simpan TargetScaler ter-fit via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted TargetScaler.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TargetScaler:
        """Muat TargetScaler terpersistensi via joblib."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"TargetScaler artifact not found: {in_path}")
        loaded = joblib.load(in_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected TargetScaler in {in_path}, got {type(loaded)!r}.")
        return loaded
