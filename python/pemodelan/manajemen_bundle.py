"""Penyimpanan dan pemuatan bundle model (model + FeaturePreprocessor + TargetScaler + metadata)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import keras

from python.transformasi_data.minmax_scaler import FeaturePreprocessor, TargetScaler

logger = logging.getLogger(__name__)


def save_model_bundle(
    bundle_dir: str | Path,
    model_obj: Any,
    model_family: str,
    preprocessor: FeaturePreprocessor,
    target_scaler: TargetScaler | None,
    metadata: dict[str, Any],
) -> Path:
    """Simpan model terlatih, preprocessor MinMaxScaler/PCA, target scaler, dan metadata."""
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
    """Muat bundle model terpersistensi beserta preprocessor, target scaler, dan metadata."""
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
