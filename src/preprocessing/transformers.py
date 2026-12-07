"""Train-only imputation, encoding, MinMaxScaler, and PCA transformers."""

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

logger = logging.getLogger(__name__)


class FeaturePreprocessor:
    """Leakage-free preprocessing transformer fitted strictly on training features.

    Applies median imputation + ``MinMaxScaler`` to continuous/binary features,
    most-frequent imputation + ``OneHotEncoder`` + ``MinMaxScaler`` to categorical
    features, and optionally ``PCA`` on the min-max scaled feature matrix.
    Never touches target variable ``cnt`` or validation/testing records during fitting.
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
        """Fit imputers, OneHotEncoder, MinMaxScaler, and optional PCA on train rows only.

        Args:
            x_train_valid: Training feature DataFrame (valid non-NaN-lag rows inside
                Inner Train only).

        Returns:
            Fitted ``FeaturePreprocessor`` instance.

        Raises:
            ValueError: If ``x_train_valid`` is empty.
        """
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
                ("imputer", SimpleImputer(strategy=self.imputation_strategy)),
                ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
            ]
        )

        transformers: list[tuple[str, Pipeline, list[str]]] = [
            ("num", numeric_pipe, self.numeric_columns)
        ]

        if self.active_categorical_columns:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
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
            self.pca = PCA(
                n_components=self.pca_variance_threshold,
                svd_solver=self.pca_svd_solver,
                random_state=self.random_seed,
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
        """Transform features using strictly pre-fitted transformers.

        Args:
            x: Feature DataFrame sharing the same input columns.

        Returns:
            Transformed 2D ``np.float64`` array.

        Raises:
            RuntimeError: If called before ``fit``.
            ValueError: If expected input columns are missing.
        """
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
        """Fit on training rows and return the transformed training array."""
        self.fit(x_train_valid)
        return self.transform(x_train_valid)

    @property
    def n_output_features(self) -> int:
        """Return output feature dimensionality after optional PCA."""
        if not self.is_fitted:
            return 0
        if self.use_pca and self.pca is not None:
            return int(self.pca.n_components_)
        return len(self.encoded_feature_names)

    def get_metadata(self) -> dict[str, Any]:
        """Return complete, serializable preprocessing, scaling, and PCA metadata."""
        if not self.is_fitted or self.column_transformer is None:
            raise RuntimeError("FeaturePreprocessor is not fitted yet.")

        num_scaler: MinMaxScaler = self.column_transformer.named_transformers_["num"].named_steps["scaler"]
        num_imputer: SimpleImputer = self.column_transformer.named_transformers_["num"].named_steps["imputer"]

        meta: dict[str, Any] = {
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
                col: float(val)
                for col, val in zip(self.numeric_columns, num_imputer.statistics_)
            },
            "numeric_scaler_data_min": {
                col: float(val)
                for col, val in zip(self.numeric_columns, num_scaler.data_min_)
            },
            "numeric_scaler_data_max": {
                col: float(val)
                for col, val in zip(self.numeric_columns, num_scaler.data_max_)
            },
            "numeric_scaler_scale": {
                col: float(val)
                for col, val in zip(self.numeric_columns, num_scaler.scale_)
            },
            "numeric_scaler_min": {
                col: float(val)
                for col, val in zip(self.numeric_columns, num_scaler.min_)
            },
            "pca_enabled": self.use_pca,
            "pca_variance_threshold": self.pca_variance_threshold if self.use_pca else None,
            "pca_n_components": int(self.pca.n_components_) if (self.use_pca and self.pca is not None) else None,
            "pca_explained_variance_ratio": (
                [float(r) for r in self.pca.explained_variance_ratio_]
                if (self.use_pca and self.pca is not None)
                else None
            ),
            "pca_cumulative_explained_variance": (
                float(np.sum(self.pca.explained_variance_ratio_))
                if (self.use_pca and self.pca is not None)
                else None
            ),
        }
        return meta

    def save(self, path: str | Path) -> Path:
        """Persist the fitted preprocessor (including scaler & PCA) via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted FeaturePreprocessor.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        logger.info("Saved FeaturePreprocessor artifact to %s", out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> FeaturePreprocessor:
        """Load a persisted ``FeaturePreprocessor`` artifact via joblib."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Preprocessor artifact not found: {in_path}")
        loaded = joblib.load(in_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FeaturePreprocessor in {in_path}, got {type(loaded)!r}.")
        return loaded
