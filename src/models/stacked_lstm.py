"""Stacked multi-layer LSTM forecaster with train-only target scaling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import keras
import numpy as np
from keras import layers

from src.models.base import TargetScaler, load_model_bundle, save_model_bundle
from src.preprocessing.transformers import FeaturePreprocessor
from src.utils.reproducibility import set_global_seed


def build_stacked_lstm(
    input_shape: tuple[int, int],
    units: Sequence[int] = (64, 32),
    dropout: float = 0.2,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build a multi-layer stacked LSTM architecture for sequence forecasting.

    Args:
        input_shape: Tuple ``(timesteps, n_features)``.
        units: Sequence of >= 2 layer widths. All intermediate layers use
            ``return_sequences=True`` and the final LSTM layer uses
            ``return_sequences=False``.
        dropout: Dropout rate applied after each LSTM layer.
        learning_rate: Adam optimizer learning rate.

    Returns:
        Compiled ``keras.Model``.
    """
    if len(input_shape) != 2 or input_shape[0] < 1 or input_shape[1] < 1:
        raise ValueError(f"Expected 2D input_shape (timesteps, features), got {input_shape}.")
    unit_list = [int(u) for u in units]
    if len(unit_list) < 2:
        raise ValueError(f"Stacked LSTM requires at least 2 LSTM layers, got units={unit_list}.")

    model_layers: list[keras.Layer] = [keras.Input(shape=input_shape)]
    for idx, layer_units in enumerate(unit_list):
        is_last = idx == len(unit_list) - 1
        model_layers.append(
            layers.LSTM(units=layer_units, return_sequences=not is_last)
        )
        model_layers.append(layers.Dropout(rate=float(dropout)))
    model_layers.append(layers.Dense(1))

    model = keras.Sequential(model_layers, name="stacked_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="mse",
        metrics=["mae"],
    )
    return model


class StackedLSTMForecaster:
    """Stacked LSTM wrapper handling target scaling, EarlyStopping, timing, and persistence."""

    model_family: str = "stacked_lstm"

    def __init__(
        self,
        units: Sequence[int] = (64, 32),
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 16,
        epochs: int = 80,
        patience: int = 12,
        min_delta: float = 0.0001,
        random_seed: int = 42,
    ) -> None:
        self.units: list[int] = [int(u) for u in units]
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.random_seed = int(random_seed)

        self.model: keras.Model | None = None
        self.target_scaler = TargetScaler()
        self.train_time_sec: float = 0.0
        self.history_: dict[str, list[float]] = {}
        self.epochs_trained: int = 0
        self.best_epoch: int = 0

    @staticmethod
    def _validate_3d_input(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(
                f"StackedLSTM expects 3D input (n_samples, timesteps, features), got shape {arr.shape}."
            )
        return arr

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> StackedLSTMForecaster:
        """Fit TargetScaler on ``y_train`` and train Stacked LSTM with EarlyStopping on ``val_loss``."""
        x_tr = self._validate_3d_input(x_train)
        x_va = self._validate_3d_input(x_val)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        y_va = np.asarray(y_val, dtype=np.float64).reshape(-1)

        keras.backend.clear_session()
        set_global_seed(self.random_seed)

        y_tr_scaled = self.target_scaler.fit_transform(y_tr)
        y_va_scaled = self.target_scaler.transform(y_va)

        input_shape = (int(x_tr.shape[1]), int(x_tr.shape[2]))
        self.model = build_stacked_lstm(
            input_shape=input_shape,
            units=self.units,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
        )

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=self.patience,
            min_delta=self.min_delta,
            restore_best_weights=True,
        )

        t0 = time.perf_counter()
        hist = self.model.fit(
            x_tr,
            y_tr_scaled,
            validation_data=(x_va, y_va_scaled),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stop],
            shuffle=False,
            verbose=0,
        )
        self.train_time_sec = float(time.perf_counter() - t0)

        self.history_ = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        val_losses = self.history_.get("val_loss", [])
        self.epochs_trained = len(val_losses)
        self.best_epoch = int(np.argmin(val_losses) + 1) if val_losses else 0
        return self

    def predict_with_timing(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Generate predictions on original ``cnt`` scale and return ``(preds, elapsed_sec)``."""
        if self.model is None or not self.target_scaler.is_fitted:
            raise RuntimeError("StackedLSTMForecaster must be fitted or loaded before predicting.")
        x_arr = self._validate_3d_input(x)
        t0 = time.perf_counter()
        scaled_preds = self.model.predict(x_arr, verbose=0).reshape(-1)
        preds = self.target_scaler.inverse_transform(scaled_preds)
        elapsed = float(time.perf_counter() - t0)
        if not np.isfinite(preds).all():
            raise ValueError("StackedLSTM produced non-finite predictions.")
        return preds.astype(np.float64), elapsed

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Generate 1D predictions in original ``cnt`` units."""
        preds, _ = self.predict_with_timing(x)
        return preds

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return model hyperparameters as a JSON-serializable dictionary."""
        return {
            "units": self.units,
            "num_layers": len(self.units),
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "patience": self.patience,
            "epochs_trained": self.epochs_trained,
            "best_epoch": self.best_epoch,
        }

    def save_bundle(
        self,
        bundle_dir: str | Path,
        preprocessor: FeaturePreprocessor,
        metadata: dict[str, Any],
    ) -> Path:
        """Save model weights, preprocessor, target scaler, and metadata."""
        if self.model is None:
            raise RuntimeError("Cannot save unfitted StackedLSTMForecaster.")
        return save_model_bundle(
            bundle_dir=bundle_dir,
            model_obj=self.model,
            model_family=self.model_family,
            preprocessor=preprocessor,
            target_scaler=self.target_scaler,
            metadata=metadata,
        )

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path) -> tuple[StackedLSTMForecaster, FeaturePreprocessor, dict[str, Any]]:
        """Reload a persisted Stacked LSTM bundle ready for inference."""
        bundle = load_model_bundle(bundle_dir)
        meta = bundle["metadata"]
        hp = meta["model"]["hyperparameters"]
        instance = cls(
            units=hp["units"],
            dropout=float(hp["dropout"]),
            learning_rate=float(hp["learning_rate"]),
            batch_size=int(hp["batch_size"]),
            epochs=int(hp["epochs"]),
            patience=int(hp.get("patience", 12)),
            random_seed=int(meta["model"]["random_seed"]),
        )
        instance.model = bundle["model"]
        if bundle["target_scaler"] is None:
            raise ValueError("Missing TargetScaler in persisted Stacked LSTM bundle.")
        instance.target_scaler = bundle["target_scaler"]
        instance.epochs_trained = int(hp.get("epochs_trained", 0))
        instance.best_epoch = int(hp.get("best_epoch", 0))
        return instance, bundle["preprocessor"], meta
