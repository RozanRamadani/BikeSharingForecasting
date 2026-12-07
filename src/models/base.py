"""Target scaling and standardized model bundle persistence utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import keras
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.preprocessing.transformers import FeaturePreprocessor

logger = logging.getLogger(__name__)


class TargetScaler:
    """MinMaxScaler wrapper for 1D regression targets fitted on ``y_train`` only."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self._scaler = MinMaxScaler(feature_range=feature_range, clip=False)
        self.is_fitted: bool = False

    def fit(self, y_train: np.ndarray) -> TargetScaler:
        """Fit ``MinMaxScaler`` strictly on 1D training targets."""
        arr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        if arr.size == 0:
            raise ValueError("Cannot fit TargetScaler on empty array.")
        self._scaler.fit(arr)
        self.is_fitted = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Transform 1D targets into min-max scaled space."""
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted before transform().")
        arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        return self._scaler.transform(arr).reshape(-1)

    def fit_transform(self, y_train: np.ndarray) -> np.ndarray:
        """Fit on ``y_train`` and return min-max scaled 1D targets."""
        return self.fit(y_train).transform(y_train)

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse-transform scaled predictions back to original ``cnt`` units."""
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted before inverse_transform().")
        arr = np.asarray(y_scaled, dtype=np.float64).reshape(-1, 1)
        return self._scaler.inverse_transform(arr).reshape(-1)

    def get_metadata(self) -> dict[str, Any]:
        """Return fitted target MinMaxScaler statistics."""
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
        """Persist fitted TargetScaler via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted TargetScaler.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TargetScaler:
        """Load persisted TargetScaler via joblib."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"TargetScaler artifact not found: {in_path}")
        loaded = joblib.load(in_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected TargetScaler in {in_path}, got {type(loaded)!r}.")
        return loaded


def save_model_bundle(
    bundle_dir: str | Path,
    model_obj: Any,
    model_family: str,
    preprocessor: FeaturePreprocessor,
    target_scaler: TargetScaler | None,
    metadata: dict[str, Any],
) -> Path:
    """Persist complete model, preprocessor, optional target scaler, and metadata.

    Args:
        bundle_dir: Target directory for this scenario-horizon bundle.
        model_obj: Trained Keras ``Model`` or Scikit-learn estimator.
        model_family: One of ``"simple_lstm"``, ``"stacked_lstm"``, or ``"random_forest"``.
        preprocessor: Fitted ``FeaturePreprocessor`` (includes ``MinMaxScaler`` & optional ``PCA``).
        target_scaler: Fitted ``TargetScaler`` for LSTM models, or ``None`` for Random Forest.
        metadata: JSON-serializable dictionary of hyperparameters, metrics, timings, and seed.

    Returns:
        Path to ``bundle_dir``.
    """
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_family in ("simple_lstm", "stacked_lstm"):
        model_file = out_dir / "model.keras"
        model_obj.save(model_file)
    elif model_family == "random_forest":
        model_file = out_dir / "model.joblib"
        joblib.dump(model_obj, model_file)
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")

    prep_file = preprocessor.save(out_dir / "preprocessor.joblib")

    target_scaler_file: str | None = None
    if target_scaler is not None:
        ts_path = target_scaler.save(out_dir / "target_scaler.joblib")
        target_scaler_file = ts_path.as_posix()

    enriched_metadata = {
        **metadata,
        "artifact_files": {
            "bundle_dir": out_dir.as_posix(),
            "model_file": model_file.as_posix(),
            "preprocessor_file": prep_file.as_posix(),
            "target_scaler_file": target_scaler_file,
        },
    }

    meta_file = out_dir / "metadata.json"
    with meta_file.open("w", encoding="utf-8") as fh:
        json.dump(enriched_metadata, fh, indent=2)

    logger.info("Saved %s bundle to %s", model_family, out_dir)
    return out_dir


def load_model_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Load persisted model, preprocessor, optional target scaler, and metadata.

    Args:
        bundle_dir: Directory saved by ``save_model_bundle``.

    Returns:
        Dictionary containing ``model``, ``model_family``, ``preprocessor``,
        ``target_scaler``, and ``metadata``.

    Raises:
        FileNotFoundError: If bundle directory or any required artifact file is missing.
        ValueError: If metadata or artifacts are corrupted or incomplete.
    """
    in_dir = Path(bundle_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Model bundle directory not found: {in_dir}")

    meta_file = in_dir / "metadata.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Model bundle metadata not found: {meta_file}")

    try:
        with meta_file.open("r", encoding="utf-8") as fh:
            metadata: dict[str, Any] = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Corrupted metadata.json in {in_dir}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"Corrupted metadata.json in {in_dir}: expected JSON object.")
    if "model" not in metadata or not isinstance(metadata["model"], dict):
        raise ValueError(f"Incomplete metadata.json in {in_dir}: missing 'model'.")
    if "family" not in metadata["model"]:
        raise ValueError(f"Incomplete metadata.json in {in_dir}: missing 'model.family'.")

    model_family = str(metadata["model"]["family"])
    if model_family in ("simple_lstm", "stacked_lstm"):
        model_path = in_dir / "model.keras"
        if not model_path.is_file():
            raise FileNotFoundError(f"LSTM model artifact not found: {model_path}")
        try:
            model_obj: Any = keras.models.load_model(model_path)
        except Exception as exc:
            raise ValueError(f"Failed to load Keras model {model_path}: {exc}") from exc
    elif model_family == "random_forest":
        model_path = in_dir / "model.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Random Forest model artifact not found: {model_path}")
        try:
            model_obj = joblib.load(model_path)
        except Exception as exc:
            raise ValueError(f"Failed to load Random Forest model {model_path}: {exc}") from exc
    else:
        raise ValueError(f"Unknown model_family in metadata: {model_family!r}")

    prep_path = in_dir / "preprocessor.joblib"
    try:
        preprocessor = FeaturePreprocessor.load(prep_path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupted preprocessor artifact {prep_path}: {exc}") from exc
    if not getattr(preprocessor, "is_fitted", False):
        raise ValueError(f"Loaded FeaturePreprocessor in {prep_path} is not fitted.")

    ts_file = in_dir / "target_scaler.joblib"
    if model_family in ("simple_lstm", "stacked_lstm"):
        if not ts_file.is_file():
            raise FileNotFoundError(
                f"Required target_scaler.joblib missing for LSTM bundle: {ts_file}"
            )
        try:
            target_scaler: TargetScaler | None = TargetScaler.load(ts_file)
        except Exception as exc:
            raise ValueError(f"Corrupted target_scaler artifact {ts_file}: {exc}") from exc
        if not getattr(target_scaler, "is_fitted", False):
            raise ValueError(f"Loaded TargetScaler in {ts_file} is not fitted.")
    else:
        target_scaler = TargetScaler.load(ts_file) if ts_file.is_file() else None

    return {
        "model": model_obj,
        "model_family": model_family,
        "preprocessor": preprocessor,
        "target_scaler": target_scaler,
        "metadata": metadata,
    }
