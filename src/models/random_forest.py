"""Random Forest Regressor forecaster supporting PCA and non-PCA tabular inputs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.models.base import load_model_bundle, save_model_bundle
from src.preprocessing.transformers import FeaturePreprocessor


def build_random_forest(
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: str | float | int = 1.0,
    random_seed: int = 42,
    n_jobs: int = -1,
) -> RandomForestRegressor:
    """Build a Scikit-learn ``RandomForestRegressor`` instance."""
    return RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_depth=None if max_depth is None else int(max_depth),
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        random_state=int(random_seed),
        n_jobs=int(n_jobs),
    )


class RandomForestForecaster:
    """Random Forest wrapper operating on original ``cnt`` target scale."""

    model_family: str = "random_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | float | int = 1.0,
        random_seed: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_seed = int(random_seed)
        self.n_jobs = int(n_jobs)

        self.model: RandomForestRegressor | None = None
        self.train_time_sec: float = 0.0

    @staticmethod
    def _validate_2d_input(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"RandomForest expects 2D tabular input (n_samples, features), got shape {arr.shape}."
            )
        return arr

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> RandomForestForecaster:
        """Fit Random Forest Regressor on 2D training features and original ``cnt`` targets."""
        del x_val, y_val  # Unused; kept for uniform forecaster signature
        x_tr = self._validate_2d_input(x_train)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)

        self.model = build_random_forest(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_seed=self.random_seed,
            n_jobs=self.n_jobs,
        )

        t0 = time.perf_counter()
        self.model.fit(x_tr, y_tr)
        self.train_time_sec = float(time.perf_counter() - t0)
        return self

    def predict_with_timing(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Generate predictions on original ``cnt`` scale and return ``(preds, elapsed_sec)``."""
        if self.model is None:
            raise RuntimeError("RandomForestForecaster must be fitted or loaded before predicting.")
        x_arr = self._validate_2d_input(x)
        t0 = time.perf_counter()
        preds = self.model.predict(x_arr).reshape(-1)
        elapsed = float(time.perf_counter() - t0)
        if not np.isfinite(preds).all():
            raise ValueError("RandomForest produced non-finite predictions.")
        return preds.astype(np.float64), elapsed

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Generate 1D predictions in original ``cnt`` units."""
        preds, _ = self.predict_with_timing(x)
        return preds

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return model hyperparameters as a JSON-serializable dictionary."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "n_jobs": self.n_jobs,
        }

    def save_bundle(
        self,
        bundle_dir: str | Path,
        preprocessor: FeaturePreprocessor,
        metadata: dict[str, Any],
    ) -> Path:
        """Save trained Random Forest model, preprocessor, and metadata."""
        if self.model is None:
            raise RuntimeError("Cannot save unfitted RandomForestForecaster.")
        return save_model_bundle(
            bundle_dir=bundle_dir,
            model_obj=self.model,
            model_family=self.model_family,
            preprocessor=preprocessor,
            target_scaler=None,
            metadata=metadata,
        )

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path) -> tuple[RandomForestForecaster, FeaturePreprocessor, dict[str, Any]]:
        """Reload a persisted Random Forest bundle ready for inference."""
        bundle = load_model_bundle(bundle_dir)
        meta = bundle["metadata"]
        hp = meta["model"]["hyperparameters"]
        instance = cls(
            n_estimators=int(hp["n_estimators"]),
            max_depth=hp["max_depth"],
            min_samples_split=int(hp["min_samples_split"]),
            min_samples_leaf=int(hp["min_samples_leaf"]),
            max_features=hp["max_features"],
            random_seed=int(meta["model"]["random_seed"]),
            n_jobs=int(hp.get("n_jobs", -1)),
        )
        instance.model = bundle["model"]
        return instance, bundle["preprocessor"], meta
