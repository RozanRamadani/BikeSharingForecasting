"""Analisis deskriptif, korelasi, deteksi outlier, dan autokorelasi UCI Bike Sharing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from python.analisis_data.visualisasi_eda import generate_eda_figures
from python.pendukung.konfigurasi import load_config
from python.preprocessing_data.muat_dataset import load_dataset
from python.preprocessing_data.validasi_data import (
    build_feature_audit_table,
    save_feature_audit,
    save_validation_report,
    validate_dataset,
)

logger = logging.getLogger(__name__)

_SEASON_LABELS: dict[int, str] = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
_WEEKDAY_LABELS: dict[int, str] = {
    0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat",
}
_WEATHER_LABELS: dict[int, str] = {
    1: "1: Clear/Partly Cloudy",
    2: "2: Mist/Cloudy",
    3: "3: Light Snow/Rain",
    4: "4: Severe Weather",
}


def _compute_iqr_outliers(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Hitung statistik outlier berbasis IQR (1.5 * IQR) dan Z-score (|z| > 3)."""
    series = df[col].astype(float)
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    iqr_mask = (series < lower_bound) | (series > upper_bound)

    std = float(series.std(ddof=1))
    mean = float(series.mean())
    if std > 0.0:
        z_scores = (series - mean) / std
        z_mask = z_scores.abs() > 3.0
    else:
        z_mask = pd.Series(False, index=df.index)

    outlier_records: list[dict[str, Any]] = []
    combined_mask = iqr_mask | z_mask
    for idx in df.index[combined_mask]:
        row = df.loc[idx]
        outlier_records.append(
            {
                "dteday": pd.Timestamp(row["dteday"]).strftime("%Y-%m-%d"),
                "value": float(row[col]),
                "cnt": int(row["cnt"]),
                "iqr_outlier": bool(iqr_mask.loc[idx]),
                "zscore_outlier": bool(z_mask.loc[idx]),
            }
        )

    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "iqr_outlier_count": int(iqr_mask.sum()),
        "zscore_gt3_count": int(z_mask.sum()),
        "records": outlier_records,
    }


def run_eda_pipeline(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Jalankan validasi, audit fitur, statistik deskriptif, dan visualisasi EDA read-only."""
    cfg = load_config(config_path)
    reports_dir = cfg.reports.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_dataset(granularity="daily", config_path=config_path, parse_dates=True, sort_chronologically=False)

    validation_report = validate_dataset(df_raw, config=cfg)
    save_validation_report(validation_report, reports_dir / "validation_report.json")

    audit_df = build_feature_audit_table(df_raw, config=cfg)
    save_feature_audit(audit_df, reports_dir / "feature_audit.csv")

    df = df_raw.sort_values(cfg.dataset.date_column, kind="mergesort").reset_index(drop=True)

    numeric_df = df.select_dtypes(include=["number"])
    desc = numeric_df.describe().T
    desc["skew"] = numeric_df.skew()
    desc["kurtosis"] = numeric_df.kurtosis()
    desc.index.name = "feature"
    desc_path = reports_dir / "eda_descriptive_stats.csv"
    desc.to_csv(desc_path)

    cnt_series = df["cnt"].astype(float)
    q1_cnt = float(cnt_series.quantile(0.25))
    q3_cnt = float(cnt_series.quantile(0.75))
    min_row = df.loc[df["cnt"].idxmin()]
    max_row = df.loc[df["cnt"].idxmax()]

    split_idx = int(len(df) * cfg.split.train_ratio)
    train_obs = df.iloc[:split_idx]
    test_obs = df.iloc[split_idx:]
    yr_stats = df.groupby("yr")["cnt"].agg(["count", "mean", "median", "std", "sum"]).to_dict(orient="index")
    mean_2011 = float(yr_stats[0]["mean"])
    mean_2012 = float(yr_stats[1]["mean"])
    yoy_growth_pct = ((mean_2012 - mean_2011) / mean_2011) * 100.0

    monthly_stats = df.groupby("mnth")["cnt"].agg(["count", "mean", "median", "std", "min", "max"]).to_dict(orient="index")
    peak_month = int(max(monthly_stats, key=lambda m: monthly_stats[m]["mean"]))
    trough_month = int(min(monthly_stats, key=lambda m: monthly_stats[m]["mean"]))

    weekday_stats = {
        _WEEKDAY_LABELS[int(k)]: {
            "weekday_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("weekday")["cnt"].agg(["count", "mean", "median", "std"]).iterrows()
    }

    day_cat = np.where(df["holiday"] == 1, "holiday", np.where(df["workingday"] == 1, "workingday", "weekend_non_holiday"))
    day_cat_stats = pd.DataFrame({"category": day_cat, "cnt": df["cnt"]}).groupby("category")["cnt"].agg(["count", "mean", "median", "std"]).to_dict(orient="index")
    workingday_binary_stats = df.groupby("workingday")["cnt"].agg(["count", "mean", "median", "std"]).to_dict(orient="index")
    holiday_binary_stats = df.groupby("holiday")["cnt"].agg(["count", "mean", "median", "std"]).to_dict(orient="index")

    weather_stats = {
        _WEATHER_LABELS[int(k)]: {
            "weathersit_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("weathersit")["cnt"].agg(["count", "mean", "median", "min", "max"]).iterrows()
    }

    predictor_cols = [
        c for c in numeric_df.columns
        if c not in set(cfg.dataset.excluded_columns) | {cfg.dataset.target_column}
    ]
    corr_with_cnt = {str(col): float(df[col].corr(df["cnt"])) for col in predictor_cols}
    sorted_corr_with_cnt = dict(sorted(corr_with_cnt.items(), key=lambda kv: abs(kv[1]), reverse=True))
    temp_atemp_corr = float(df["temp"].corr(df["atemp"]))

    outlier_summary = {col: _compute_iqr_outliers(df, col) for col in ("cnt", "temp", "atemp", "hum", "windspeed")}

    season_stats = {
        _SEASON_LABELS[int(k)]: {
            "season_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("season")["cnt"].agg(["count", "mean", "median", "std"]).iterrows()
    }
    autocorrelations = {f"lag_{lag}": float(df["cnt"].autocorr(lag=lag)) for lag in (1, 2, 3, 7, 14, 21, 30, 365)}

    figures = generate_eda_figures(df, cfg.reports.figures_dir, cfg.split.train_ratio)

    summary: dict[str, Any] = {
        "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "target_distribution": {
            "mean": float(cnt_series.mean()),
            "std": float(cnt_series.std(ddof=1)),
            "median": float(cnt_series.median()),
            "q1": q1_cnt,
            "q3": q3_cnt,
            "iqr": q3_cnt - q1_cnt,
            "min": int(cnt_series.min()),
            "min_date": pd.Timestamp(min_row["dteday"]).strftime("%Y-%m-%d"),
            "max": int(cnt_series.max()),
            "max_date": pd.Timestamp(max_row["dteday"]).strftime("%Y-%m-%d"),
            "skew": float(cnt_series.skew()),
            "kurtosis": float(cnt_series.kurtosis()),
        },
        "time_trend": {
            "year_2011": {k: float(v) if k != "count" else int(v) for k, v in yr_stats[0].items()},
            "year_2012": {k: float(v) if k != "count" else int(v) for k, v in yr_stats[1].items()},
            "yoy_mean_growth_percent": float(yoy_growth_pct),
            "observational_chronological_split_80_20": {
                "train_rows": int(len(train_obs)),
                "train_start": pd.Timestamp(train_obs["dteday"].min()).strftime("%Y-%m-%d"),
                "train_end": pd.Timestamp(train_obs["dteday"].max()).strftime("%Y-%m-%d"),
                "train_cnt_mean": float(train_obs["cnt"].mean()),
                "test_rows": int(len(test_obs)),
                "test_start": pd.Timestamp(test_obs["dteday"].min()).strftime("%Y-%m-%d"),
                "test_end": pd.Timestamp(test_obs["dteday"].max()).strftime("%Y-%m-%d"),
                "test_cnt_mean": float(test_obs["cnt"].mean()),
            },
        },
        "monthly_pattern": {
            "by_month": {str(int(m)): {k: float(v) if k != "count" else int(v) for k, v in row.items()} for m, row in monthly_stats.items()},
            "peak_month": peak_month,
            "trough_month": trough_month,
        },
        "weekday_pattern": weekday_stats,
        "workingday_vs_holiday": {
            "three_way_breakdown": {str(k): {s: float(v) if s != "count" else int(v) for s, v in r.items()} for k, r in day_cat_stats.items()},
            "workingday_binary": {str(int(k)): {s: float(v) if s != "count" else int(v) for s, v in r.items()} for k, r in workingday_binary_stats.items()},
            "holiday_binary": {str(int(k)): {s: float(v) if s != "count" else int(v) for s, v in r.items()} for k, r in holiday_binary_stats.items()},
        },
        "weather_impact": weather_stats,
        "correlations": {
            "predictor_pearson_with_cnt": sorted_corr_with_cnt,
            "temp_vs_atemp_pearson": temp_atemp_corr,
        },
        "outliers": outlier_summary,
        "seasonality_and_autocorrelation": {
            "by_season": season_stats,
            "cnt_autocorrelations": autocorrelations,
        },
        "generated_artifacts": {
            "descriptive_stats_csv": desc_path.as_posix(),
            "validation_report_json": (reports_dir / "validation_report.json").as_posix(),
            "feature_audit_csv": (reports_dir / "feature_audit.csv").as_posix(),
            "figures": figures,
        },
    }

    summary_path = reports_dir / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Completed EDA pipeline; summary saved to %s", summary_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run_eda_pipeline()
