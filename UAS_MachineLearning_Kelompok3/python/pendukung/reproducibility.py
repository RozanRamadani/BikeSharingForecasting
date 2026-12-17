"""Kontrol random seed deterministik untuk Python, NumPy, dan TensorFlow/Keras."""

from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int = 42) -> None:
    """Tetapkan random seed seragam untuk reproduksibilitas eksperimen."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
