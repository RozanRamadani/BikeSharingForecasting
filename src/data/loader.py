"""Read-only dataset loading utilities for the Bike Sharing dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from src.config import load_config

logger = logging.getLogger(__name__)


def load_dataset(
    source_path: str | Path | None = None,
    granularity: Literal["daily", "hourly"] = "daily",
    config_path: str | Path = "configs/default.yaml",
    parse_dates: bool = True,
    sort_chronologically: bool = False,
) -> pd.DataFrame:
    """Load the Bike Sharing dataset in read-only mode without modifying raw files.

    Args:
        source_path: Optional explicit CSV file path. If omitted, uses the path
            from ``configs/default.yaml`` matching ``granularity``.
        granularity: Dataset granularity (``"daily"`` for ``day.csv`` or
            ``"hourly"`` for ``hour.csv``).
        config_path: Path to the centralized YAML configuration file.
        parse_dates: Whether to parse the configured date column to ``datetime64[ns]``.
        sort_chronologically: Whether to sort ascending by date (and ``hr`` if
            present). Defaults to ``False`` so validation inspects raw ordering.

    Returns:
        Loaded ``pd.DataFrame`` copy.

    Raises:
        FileNotFoundError: If the resolved CSV file does not exist.
        ValueError: If ``granularity`` is not ``"daily"`` or ``"hourly"``.
    """
    config = load_config(config_path)

    if source_path is not None:
        csv_path = Path(source_path)
    elif granularity == "daily":
        csv_path = config.dataset.daily_file
    elif granularity == "hourly":
        csv_path = config.dataset.hourly_file
    else:
        raise ValueError(f"Unsupported granularity: {granularity!r}. Use 'daily' or 'hourly'.")

    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    date_col = config.dataset.date_column

    if parse_dates and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if sort_chronologically and date_col in df.columns:
        sort_cols = [date_col]
        if "hr" in df.columns:
            sort_cols.append("hr")
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    logger.info("Loaded dataset from %s with shape %s", csv_path, df.shape)
    return df
