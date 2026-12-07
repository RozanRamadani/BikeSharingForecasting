"""Validasi skema, urutan kronologis, konsistensi target, dan audit peran fitur."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from python.pendukung.konfigurasi import AppConfig, load_config
from python.preprocessing_data.cek_missing_value import periksa_missing_value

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
        "Keep as categorical/one-hot predictor; verify interaction with PCA scaling.",
    ),
    "yr": (
        "Year indicator (0: 2011, 1: 2012).",
        "predictor",
        "Captures YoY demand growth across 2011-2012 under chronological 80/20 split.",
    ),
    "mnth": (
        "Month of year (1 to 12).",
        "predictor",
        "Encode cyclically (sin/cos) to capture periodic seasonality.",
    ),
    "holiday": (
        "Binary public holiday indicator (0: no, 1: yes).",
        "predictor",
        "Retain as binary predictor; sparse positive class (~3%), useful for holiday demand drops.",
    ),
    "weekday": (
        "Day of week (0 to 6).",
        "predictor",
        "Encode cyclically (sin/cos) to preserve weekly periodicity without false linear order.",
    ),
    "workingday": (
        "Binary working day indicator (1: neither weekend nor holiday, 0: otherwise).",
        "predictor",
        "Retain as binary predictor reflecting weekday commuter vs. leisure behavior.",
    ),
    "weathersit": (
        "Weather situation category (1: Clear/Partly Cloudy, 2: Mist/Cloudy, 3: Light Snow/Rain, 4: Severe).",
        "predictor",
        "Retain; encode cleanly (one-hot) and handle rare categories on train split.",
    ),
    "temp": (
        "Normalized ambient temperature in Celsius (divided by 41).",
        "predictor",
        "Retain and scale with MinMaxScaler on train split only; strongly collinear with atemp.",
    ),
    "atemp": (
        "Normalized feeling temperature in Celsius (divided by 50).",
        "predictor",
        "Retain for comparison; highly collinear with temp—handled cleanly by PCA.",
    ),
    "hum": (
        "Normalized relative humidity (divided by 100).",
        "predictor",
        "Retain and scale on train split; mask exact-zero anomaly and impute with train-only median.",
    ),
    "windspeed": (
        "Normalized wind speed (divided by 67).",
        "predictor",
        "Retain and scale on train split.",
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


def validate_dataset(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Validasi skema, missing value, duplikat, kronologi, konsistensi target, dan flag leakage."""
    cfg = config or load_config()
    date_col = cfg.dataset.date_column
    target_col = cfg.dataset.target_column
    expected_cols = list(cfg.dataset.expected_daily_columns)
    actual_cols = [str(c) for c in df.columns]

    missing_columns = [c for c in expected_cols if c not in actual_cols]
    extra_columns = [c for c in actual_cols if c not in expected_cols]
    schema_valid = len(missing_columns) == 0

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_summary = periksa_missing_value(df)
    missing_per_col = missing_summary["missing_per_column"]
    total_missing = missing_summary["total_missing"]
    duplicate_rows_count = int(df.duplicated().sum())

    findings: list[dict[str, str]] = []

    if missing_columns:
        findings.append(
            {
                "severity": "error",
                "category": "schema",
                "message": f"Missing expected columns: {missing_columns}",
                "recommendation": "Verify raw CSV source against UCI schema before proceeding.",
            }
        )
    if extra_columns:
        findings.append(
            {
                "severity": "info",
                "category": "schema",
                "message": f"Extra columns present relative to daily schema: {extra_columns}",
                "recommendation": "Confirm whether hourly granularity ('hr') or custom fields are intended.",
            }
        )
    if total_missing > 0:
        cols_with_na = missing_summary["columns_with_missing"]
        findings.append(
            {
                "severity": "error",
                "category": "missing_values",
                "message": f"Detected {total_missing} missing values across columns: {cols_with_na}",
                "recommendation": "Apply strictly causal imputation fitted on training split only.",
            }
        )
    if duplicate_rows_count > 0:
        findings.append(
            {
                "severity": "error",
                "category": "duplicates",
                "message": f"Detected {duplicate_rows_count} exact duplicate rows.",
                "recommendation": "Inspect duplicate records and resolve prior to sequence generation.",
            }
        )

    duplicate_dates_count = 0
    duplicate_dates: list[str] = []
    is_chronological = False
    out_of_order_count = 0
    min_date: str | None = None
    max_date: str | None = None
    expected_calendar_days: int | None = None
    missing_calendar_dates_count = 0
    missing_calendar_dates: list[str] = []
    unparseable_dates_count = 0

    if date_col in df.columns:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        unparseable_dates_count = int(parsed_dates.isna().sum())
        valid_dates = parsed_dates.dropna()

        if unparseable_dates_count > 0:
            findings.append(
                {
                    "severity": "error",
                    "category": "temporal_parsing",
                    "message": f"Found {unparseable_dates_count} unparseable values in '{date_col}'.",
                    "recommendation": "Check raw date formatting before chronological indexing.",
                }
            )

        if not valid_dates.empty:
            dup_mask = valid_dates.duplicated(keep=False)
            duplicate_dates_count = int(valid_dates.duplicated().sum())
            duplicate_dates = sorted({d.strftime("%Y-%m-%d") for d in valid_dates[dup_mask]})
            if duplicate_dates_count > 0:
                findings.append(
                    {
                        "severity": "error",
                        "category": "duplicate_dates",
                        "message": f"Detected {duplicate_dates_count} duplicate date entries: {duplicate_dates[:10]}",
                        "recommendation": "Verify daily granularity uniqueness; do not feed duplicate daily timestamps into sequences.",
                    }
                )

            diffs = valid_dates.diff().dropna()
            out_of_order_count = int((diffs < pd.Timedelta(0)).sum())
            is_chronological = bool(valid_dates.is_monotonic_increasing and out_of_order_count == 0)
            if not is_chronological:
                findings.append(
                    {
                        "severity": "error",
                        "category": "chronological_order",
                        "message": f"Timestamps are not strictly monotonic increasing (out-of-order steps: {out_of_order_count}).",
                        "recommendation": "Sort records chronologically by dteday before any splitting or window construction.",
                    }
                )

            min_dt = valid_dates.min()
            max_dt = valid_dates.max()
            min_date = min_dt.strftime("%Y-%m-%d")
            max_date = max_dt.strftime("%Y-%m-%d")
            full_range = pd.date_range(min_dt, max_dt, freq="D")
            expected_calendar_days = int(len(full_range))
            observed_set = set(valid_dates.dt.normalize())
            missing_dts = sorted(d.strftime("%Y-%m-%d") for d in full_range if d not in observed_set)
            missing_calendar_dates_count = len(missing_dts)
            missing_calendar_dates = missing_dts
            if missing_calendar_dates_count > 0:
                findings.append(
                    {
                        "severity": "warning",
                        "category": "temporal_continuity",
                        "message": f"Missing {missing_calendar_dates_count} calendar days between {min_date} and {max_date}.",
                        "recommendation": "Handle date gaps explicitly before fixed-step sliding window construction.",
                    }
                )
    else:
        findings.append(
            {
                "severity": "error",
                "category": "temporal_parsing",
                "message": f"Configured date column '{date_col}' is absent.",
                "recommendation": "Ensure date column is present for chronological splitting.",
            }
        )

    numeric_cols = df.select_dtypes(include=["number"]).columns
    negative_values_per_col: dict[str, int] = {}
    for col in numeric_cols:
        neg_cnt = int((df[col] < 0).sum())
        if neg_cnt > 0:
            negative_values_per_col[str(col)] = neg_cnt
    has_negative_values = len(negative_values_per_col) > 0
    if has_negative_values:
        findings.append(
            {
                "severity": "error",
                "category": "implausible_values",
                "message": f"Negative numeric values found: {negative_values_per_col}",
                "recommendation": "Inspect negative records; rental counts and normalized weather ratios cannot be negative.",
            }
        )

    domain_anomalies: dict[str, int] = {}
    for norm_col in ("temp", "atemp", "hum", "windspeed"):
        if norm_col in df.columns:
            out_bounds = int(((df[norm_col] < 0.0) | (df[norm_col] > 1.0)).sum())
            if out_bounds > 0:
                domain_anomalies[f"{norm_col}_outside_0_1"] = out_bounds
            zero_cnt = int((df[norm_col] == 0.0).sum())
            if zero_cnt > 0 and norm_col in ("hum", "windspeed"):
                domain_anomalies[f"{norm_col}_exact_zero"] = zero_cnt
                findings.append(
                    {
                        "severity": "warning",
                        "category": "domain_anomaly",
                        "message": f"Column '{norm_col}' contains {zero_cnt} exact zero value(s).",
                        "recommendation": (
                            f"Evaluate whether exact zero '{norm_col}' represents sensor dropout; "
                            "treat carefully using train-only median imputation."
                        ),
                    }
                )

    target_present = target_col in df.columns
    target_stats: dict[str, Any] = {"target_present": target_present}
    target_negative_count = 0
    if target_present and pd.api.types.is_numeric_dtype(df[target_col]):
        target_series = df[target_col].dropna()
        target_negative_count = int((target_series < 0).sum())
        target_stats.update(
            {
                "target_min": float(target_series.min()) if not target_series.empty else None,
                "target_max": float(target_series.max()) if not target_series.empty else None,
                "target_mean": float(target_series.mean()) if not target_series.empty else None,
                "target_median": float(target_series.median()) if not target_series.empty else None,
                "target_zero_count": int((target_series == 0).sum()),
                "target_negative_count": target_negative_count,
            }
        )
    else:
        findings.append(
            {
                "severity": "error",
                "category": "target",
                "message": f"Target column '{target_col}' is missing or non-numeric.",
                "recommendation": "Verify dataset includes numeric target column 'cnt'.",
            }
        )

    present_leakage_cols = [c for c in cfg.dataset.leakage_columns if c in df.columns]
    if present_leakage_cols:
        findings.append(
            {
                "severity": "warning",
                "category": "leakage_guard",
                "message": f"Target-component leakage columns present in raw data: {present_leakage_cols}",
                "recommendation": "Drop 'casual' and 'registered' prior to feature engineering, scaling, PCA, and modeling.",
            }
        )

    cnt_consistency_checked = False
    cnt_equals_casual_plus_registered = False
    mismatch_count = 0
    if target_present and "casual" in df.columns and "registered" in df.columns:
        cnt_consistency_checked = True
        mismatch_mask = (df["casual"] + df["registered"]) != df[target_col]
        mismatch_count = int(mismatch_mask.sum())
        cnt_equals_casual_plus_registered = mismatch_count == 0
        if not cnt_equals_casual_plus_registered:
            findings.append(
                {
                    "severity": "error",
                    "category": "target_consistency",
                    "message": f"Detected {mismatch_count} row(s) where casual + registered != cnt.",
                    "recommendation": "Audit inconsistent rows before modeling.",
                }
            )
        else:
            findings.append(
                {
                    "severity": "info",
                    "category": "target_consistency",
                    "message": "Verified cnt == casual + registered across 100% of observations (0 mismatches).",
                    "recommendation": "Confirms casual and registered must remain strictly excluded from predictor features.",
                }
            )

    if "instant" in df.columns:
        findings.append(
            {
                "severity": "info",
                "category": "identifier_guard",
                "message": "Identifier column 'instant' is present in raw data.",
                "recommendation": "Exclude 'instant' from predictor features to prevent spurious index memorization.",
            }
        )

    is_valid = (
        schema_valid
        and target_present
        and total_missing == 0
        and duplicate_rows_count == 0
        and duplicate_dates_count == 0
        and unparseable_dates_count == 0
        and is_chronological
        and target_negative_count == 0
        and not has_negative_values
        and (not cnt_consistency_checked or cnt_equals_casual_plus_registered)
    )

    return {
        "is_valid": bool(is_valid),
        "row_count": int(df.shape[0]),
        "col_count": int(df.shape[1]),
        "schema": {
            "schema_valid": schema_valid,
            "expected_columns": expected_cols,
            "actual_columns": actual_cols,
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
        },
        "dtypes": dtypes,
        "missing_values": {
            "total_missing": total_missing,
            "missing_per_column": missing_per_col,
        },
        "duplicates": {
            "duplicate_rows_count": duplicate_rows_count,
            "duplicate_dates_count": duplicate_dates_count,
            "duplicate_dates": duplicate_dates,
        },
        "temporal": {
            "date_column": date_col,
            "unparseable_dates_count": unparseable_dates_count,
            "is_chronological": is_chronological,
            "out_of_order_count": out_of_order_count,
            "min_date": min_date,
            "max_date": max_date,
            "expected_calendar_days": expected_calendar_days,
            "missing_calendar_dates_count": missing_calendar_dates_count,
            "missing_calendar_dates": missing_calendar_dates,
        },
        "values": {
            "has_negative_values": has_negative_values,
            "negative_values_per_column": negative_values_per_col,
            "domain_anomalies": domain_anomalies,
        },
        "target": target_stats,
        "leakage_and_consistency": {
            "leakage_columns_present": present_leakage_cols,
            "cnt_consistency_checked": cnt_consistency_checked,
            "cnt_equals_casual_plus_registered": cnt_equals_casual_plus_registered,
            "mismatch_count": mismatch_count,
        },
        "findings": findings,
    }


def save_validation_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Simpan laporan validasi ke berkas JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved validation report to %s", path)
    return path


def build_feature_audit_table(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Bangun tabel audit peran setiap kolom dataset tanpa memodifikasi data mentah."""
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
    """Simpan tabel audit fitur ke CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(path, index=False)
    logger.info("Saved feature audit table to %s", path)
    return path
