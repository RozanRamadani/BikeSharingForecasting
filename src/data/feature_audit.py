"""Feature audit specification and reporting for the UCI Bike Sharing dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)

_FEATURE_SPEC: dict[str, tuple[str, str, str]] = {
    "instant": (
        "Sequential record index (1 to N).",
        "identifier",
        "Exclude from predictor matrix to avoid index memorization.",
    ),
    "dteday": (
        "Calendar date string/timestamp (YYYY-MM-DD).",
        "temporal_index",
        "Parse as datetime for chronological ordering, 80/20 splitting, and causal calendar derivation; do not feed raw string.",
    ),
    "season": (
        "Season code (1: spring, 2: summer, 3: fall, 4: winter).",
        "predictor",
        "Keep as categorical/one-hot or ordinal-evaluated predictor; verify interaction with PCA scaling.",
    ),
    "yr": (
        "Year indicator (0: 2011, 1: 2012).",
        "predictor",
        "Evaluate carefully: captures YoY demand growth across 2011-2012, but verify generalization under chronological 80/20 split.",
    ),
    "mnth": (
        "Month of year (1 to 12).",
        "predictor",
        "Consider cyclical sin/cos encoding or one-hot encoding in Milestone 3 to capture periodic seasonality.",
    ),
    "holiday": (
        "Binary public holiday indicator (0: no, 1: yes).",
        "predictor",
        "Retain as binary predictor; sparse positive class (~3%), useful for holiday demand drops.",
    ),
    "weekday": (
        "Day of week (0 to 6).",
        "predictor",
        "Evaluate cyclical sin/cos or one-hot encoding to preserve weekly periodicity without false linear order.",
    ),
    "workingday": (
        "Binary working day indicator (1: neither weekend nor holiday, 0: otherwise).",
        "predictor",
        "Retain as binary predictor reflecting weekday commuter vs. leisure behavior.",
    ),
    "weathersit": (
        "Weather situation category (1: Clear/Partly Cloudy, 2: Mist/Cloudy, 3: Light Snow/Rain, 4: Severe).",
        "predictor",
        "Retain; encode cleanly (ordinal or one-hot) and check rare category handling on train split.",
    ),
    "temp": (
        "Normalized ambient temperature in Celsius (divided by 41).",
        "predictor",
        "Retain and standardize on train split only; strongly collinear with atemp (PCA helpful here).",
    ),
    "atemp": (
        "Normalized feeling temperature in Celsius (divided by 50).",
        "predictor",
        "Retain for comparison; highly collinear with temp—keep for PCA scenarios and evaluate VIF/redundancy for non-PCA scenarios.",
    ),
    "hum": (
        "Normalized relative humidity (divided by 100).",
        "predictor",
        "Retain and scale on train split; inspect exact-zero anomaly (if present) before deciding train-only imputation.",
    ),
    "windspeed": (
        "Normalized wind speed (divided by 67).",
        "predictor",
        "Retain and scale on train split; inspect any exact-zero windspeed anomaly.",
    ),
    "casual": (
        "Daily count of casual (non-registered) bike users.",
        "leakage",
        "MUST EXCLUDE from predictors: casual + registered = cnt identically (causes direct target leakage).",
    ),
    "registered": (
        "Daily count of registered bike users.",
        "leakage",
        "MUST EXCLUDE from predictors: casual + registered = cnt identically (causes direct target leakage).",
    ),
    "cnt": (
        "Total daily rental bike count (casual + registered).",
        "target",
        "Target variable for Daily (t+1) and Weekly (sum t+1..t+7) forecasting; historical lags up to t may be engineered causally.",
    ),
}


def build_feature_audit_table(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Create a structured audit table for every column without modifying raw data.

    Args:
        df: Loaded dataset DataFrame.
        config: Optional ``AppConfig`` instance.

    Returns:
        DataFrame with columns ``column_name``, ``dtype``, ``description``,
        ``role``, and ``recommendation``.
    """
    cfg = config or load_config()
    rows: list[dict[str, str]] = []

    for col in df.columns:
        col_name = str(col)
        dtype_str = str(df[col_name].dtype)
        if col_name in _FEATURE_SPEC:
            desc, role, rec = _FEATURE_SPEC[col_name]
        elif col_name in cfg.dataset.leakage_columns:
            desc = "Configured leakage column."
            role = "leakage"
            rec = "MUST EXCLUDE from predictor features."
        elif col_name in cfg.dataset.identifier_columns:
            desc = "Configured identifier column."
            role = "identifier"
            rec = "Exclude from predictor features."
        else:
            desc = "Unclassified column."
            role = "unclassified"
            rec = "Audit domain semantics before modeling."

        rows.append(
            {
                "column_name": col_name,
                "dtype": dtype_str,
                "description": desc,
                "role": role,
                "recommendation": rec,
            }
        )

    return pd.DataFrame(rows)


def save_feature_audit(audit_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the feature audit DataFrame to CSV.

    Args:
        audit_df: DataFrame returned by ``build_feature_audit_table``.
        output_path: Output CSV path.

    Returns:
        Path to the saved CSV file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(path, index=False)
    logger.info("Saved feature audit table to %s", path)
    return path
