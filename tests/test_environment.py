"""Environment verification tests for the Bike Sharing Forecasting backend.

Validates Python 3.11 runtime, core CPU-only ML/DL package imports, and basic
deterministic operations across NumPy, Pandas, TensorFlow (CPU), Scikit-learn,
and PyYAML without downloading datasets or training project models.
"""

from __future__ import annotations

import importlib
import sys

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler


def test_python_version() -> None:
    """Verify that the active interpreter runs Python 3.11 or newer."""
    assert sys.version_info >= (3, 11)


def test_core_dependencies_importable() -> None:
    """Verify all required backend and UI dependencies import cleanly with versions."""
    matplotlib.use("Agg")
    module_names: list[str] = [
        "tensorflow",
        "keras",
        "numpy",
        "pandas",
        "sklearn",
        "joblib",
        "matplotlib",
        "seaborn",
        "yaml",
        "streamlit",
        "pytest",
    ]
    for name in module_names:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", None)
        assert isinstance(version, str) and len(version.strip()) > 0


def test_numpy_operations() -> None:
    """Verify basic deterministic NumPy vector and matrix operations."""
    vec_a: np.ndarray = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    vec_b: np.ndarray = np.array([2.0, 0.5, 1.0, 2.5], dtype=np.float64)

    dot_result: float = float(np.dot(vec_a, vec_b))
    assert vec_a.shape == (4,)
    assert np.isclose(dot_result, 16.0)
    assert np.isclose(float(np.mean(vec_a)), 2.5)


def test_pandas_operations() -> None:
    """Verify chronological DataFrame indexing and 7-day rolling sum."""
    dates: pd.DatetimeIndex = pd.date_range("2026-01-01", periods=10, freq="D")
    df: pd.DataFrame = pd.DataFrame(
        {"dteday": dates, "cnt": np.arange(1, 11, dtype=np.int64)}
    ).set_index("dteday")

    assert df.index.is_monotonic_increasing
    rolling_7d: pd.Series = df["cnt"].rolling(window=7).sum()
    assert pd.isna(rolling_7d.iloc[5])
    assert float(rolling_7d.iloc[6]) == 28.0
    assert float(rolling_7d.iloc[-1]) == 49.0


def test_tensorflow_cpu_operations() -> None:
    """Verify CPU-only TensorFlow device visibility and simple tensor math."""
    cpu_devices = tf.config.list_physical_devices("CPU")
    gpu_devices = tf.config.list_physical_devices("GPU")

    assert len(cpu_devices) >= 1
    assert len(gpu_devices) == 0

    with tf.device("/CPU:0"):
        mat_a = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
        mat_b = tf.constant([[5.0, 6.0], [7.0, 8.0]], dtype=tf.float32)
        product = tf.matmul(mat_a, mat_b)
        result = tf.reduce_sum(product)

    assert "CPU" in result.device.upper()
    assert np.isclose(float(result.numpy()), 134.0)


def test_sklearn_simple_estimator() -> None:
    """Verify MinMaxScaler and RandomForestRegressor smoke workflow on synthetic data."""
    rng = np.random.default_rng(seed=42)
    features: np.ndarray = rng.normal(loc=0.0, scale=1.0, size=(12, 3))
    targets: np.ndarray = 2.0 * features[:, 0] - 0.5 * features[:, 1] + 10.0

    x_train, x_test = features[:8], features[8:]
    y_train = targets[:8]

    scaler = MinMaxScaler()
    x_train_scaled: np.ndarray = scaler.fit_transform(x_train)
    x_test_scaled: np.ndarray = scaler.transform(x_test)

    assert float(x_train_scaled.min()) >= -1e-9
    assert float(x_train_scaled.max()) <= 1.0 + 1e-9

    model = RandomForestRegressor(n_estimators=5, random_state=42)
    model.fit(x_train_scaled, y_train)
    preds: np.ndarray = model.predict(x_test_scaled)

    assert preds.shape == (4,)
    assert np.isfinite(preds).all()


def test_yaml_config_roundtrip() -> None:
    """Verify PyYAML safe serialization and deserialization round-trip."""
    sample_config: dict[str, object] = {
        "seed": 42,
        "split_ratio": 0.8,
        "horizons": ["daily", "weekly"],
        "pca": {"enabled": True, "variance_threshold": 0.95},
    }
    dumped: str = yaml.safe_dump(sample_config, sort_keys=False)
    loaded: dict[str, object] = yaml.safe_load(dumped)
    assert loaded == sample_config
