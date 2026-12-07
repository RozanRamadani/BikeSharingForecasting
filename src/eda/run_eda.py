"""Decision-oriented exploratory data analysis for the UCI Bike Sharing dataset."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import AppConfig, load_config
from src.data.feature_audit import build_feature_audit_table, save_feature_audit
from src.data.loader import load_dataset
from src.data.validator import save_validation_report, validate_dataset

logger = logging.getLogger(__name__)

_SEASON_LABELS: dict[int, str] = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
_WEEKDAY_LABELS: dict[int, str] = {
    0: "Sun",
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
}
_WEATHER_LABELS: dict[int, str] = {
    1: "1: Clear/Partly Cloudy",
    2: "2: Mist/Cloudy",
    3: "3: Light Snow/Rain",
    4: "4: Severe Weather",
}


def _compute_iqr_outliers(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Compute IQR-based (1.5 * IQR) and Z-score (|z| > 3) outlier statistics."""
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


def _generate_figures(df: pd.DataFrame, figures_dir: Path, train_ratio: float) -> list[str]:
    """Generate and save all 8 EDA diagnostic figures under ``figures_dir``."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[str] = []

    # 1. Target cnt distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["cnt"], bins=30, kde=True, ax=axes[0], color="#1f77b4")
    axes[0].axvline(df["cnt"].mean(), color="#d62728", linestyle="--", label=f"Mean ({df['cnt'].mean():.1f})")
    axes[0].axvline(df["cnt"].median(), color="#2ca02c", linestyle="-.", label=f"Median ({df['cnt'].median():.1f})")
    axes[0].set_title("Distribution of Daily Bike Rentals (cnt)")
    axes[0].set_xlabel("Daily Rental Count (cnt)")
    axes[0].set_ylabel("Frequency (Days)")
    axes[0].legend()

    sns.boxplot(x=df["cnt"], ax=axes[1], color="#6baed6")
    axes[1].set_title("Boxplot of Daily Bike Rentals (cnt)")
    axes[1].set_xlabel("Daily Rental Count (cnt)")
    fig.tight_layout()
    p1 = figures_dir / "01_cnt_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1.as_posix())

    # 2. Time series trend with 7-day / 30-day moving averages & 80/20 boundary
    split_idx = int(len(df) * train_ratio)
    split_date = pd.Timestamp(df.iloc[split_idx]["dteday"])
    roll_7 = df["cnt"].rolling(7).mean()
    roll_30 = df["cnt"].rolling(30).mean()

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(df["dteday"], df["cnt"], color="#aec7e8", linewidth=1.0, label="Daily cnt")
    ax.plot(df["dteday"], roll_7, color="#1f77b4", linewidth=1.6, label="7-Day Moving Avg")
    ax.plot(df["dteday"], roll_30, color="#ff7f0e", linewidth=2.2, label="30-Day Moving Avg")
    ax.axvline(split_date, color="#d62728", linestyle="--", linewidth=1.8, label=f"80/20 Chronological Split ({split_date.strftime('%Y-%m-%d')})")
    ax.set_title("Daily Bike Rental Count Over Time (2011–2012)")
    ax.set_xlabel("Date (dteday)")
    ax.set_ylabel("Daily Rental Count (cnt)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p2 = figures_dir / "02_cnt_time_series_trend.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_files.append(p2.as_posix())

    # 3. Monthly pattern comparing 2011 vs 2012
    monthly_df = df.copy()
    monthly_df["Year"] = monthly_df["yr"].map({0: "2011", 1: "2012"})
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly_df, x="mnth", y="cnt", hue="Year", marker="o", estimator="mean", errorbar="sd", ax=ax)
    ax.set_xticks(range(1, 13))
    ax.set_title("Monthly Average Bike Rentals by Year (Mean +/- 1 SD)")
    ax.set_xlabel("Month (1 = Jan, 12 = Dec)")
    ax.set_ylabel("Average Daily Rental Count (cnt)")
    ax.legend(title="Year")
    fig.tight_layout()
    p3 = figures_dir / "03_monthly_pattern.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(p3.as_posix())

    # 4. Weekday pattern
    wk_df = df.copy()
    wk_df["weekday_name"] = wk_df["weekday"].map(_WEEKDAY_LABELS)
    order = [_WEEKDAY_LABELS[i] for i in range(7)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=wk_df, x="weekday_name", y="cnt", order=order, ax=axes[0], color="#74c476")
    axes[0].set_title("Daily Rental Distribution by Day of Week")
    axes[0].set_xlabel("Day of Week")
    axes[0].set_ylabel("Rental Count (cnt)")

    wk_means = wk_df.groupby("weekday_name", observed=True)["cnt"].mean().reindex(order)
    axes[1].bar(wk_means.index, wk_means.values, color="#31a354")
    axes[1].set_title("Mean Daily Rentals by Day of Week")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Mean Rental Count (cnt)")
    fig.tight_layout()
    p4 = figures_dir / "04_weekday_pattern.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_files.append(p4.as_posix())

    # 5. Working day vs Weekend vs Holiday
    day_type = np.where(
        df["holiday"] == 1,
        "Holiday",
        np.where(df["workingday"] == 1, "Working Day", "Weekend (Non-Holiday)"),
    )
    dt_df = pd.DataFrame({"day_type": day_type, "cnt": df["cnt"]})
    dt_order = ["Working Day", "Weekend (Non-Holiday)", "Holiday"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=dt_df, x="day_type", y="cnt", order=dt_order, ax=axes[0], palette="Set2", hue="day_type", legend=False)
    axes[0].set_title("Bike Rentals: Working Day vs. Weekend vs. Holiday")
    axes[0].set_xlabel("Day Category")
    axes[0].set_ylabel("Rental Count (cnt)")

    dt_means = dt_df.groupby("day_type")["cnt"].agg(["mean", "count"]).reindex(dt_order)
    bars = axes[1].bar(dt_means.index, dt_means["mean"], color=["#66c2a5", "#fc8d62", "#8da0cb"])
    for bar, n_days in zip(bars, dt_means["count"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 80,
            f"n={int(n_days)}\n({bar.get_height():.0f})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylim(0, float(dt_means["mean"].max()) * 1.2)
    axes[1].set_title("Mean Rentals & Sample Count by Day Category")
    axes[1].set_xlabel("Day Category")
    axes[1].set_ylabel("Mean Rental Count (cnt)")
    fig.tight_layout()
    p5 = figures_dir / "05_workingday_vs_holiday.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_files.append(p5.as_posix())

    # 6. Weather impact
    w_df = df.copy()
    w_df["weather_label"] = w_df["weathersit"].map(_WEATHER_LABELS)
    present_labels = [_WEATHER_LABELS[k] for k in sorted(df["weathersit"].unique())]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.boxplot(data=w_df, x="weather_label", y="cnt", order=present_labels, ax=axes[0, 0], color="#9ecae1")
    axes[0, 0].set_title("Bike Rentals by Weather Situation")
    axes[0, 0].set_xlabel("Weather Category")
    axes[0, 0].set_ylabel("Rental Count (cnt)")
    plt.setp(axes[0, 0].get_xticklabels(), rotation=12, ha="right")

    sns.scatterplot(data=df, x="temp", y="cnt", hue="yr", alpha=0.65, ax=axes[0, 1])
    axes[0, 1].set_title("Normalized Temperature (temp) vs. cnt")
    axes[0, 1].set_xlabel("Normalized Temperature (temp / 41 C)")
    axes[0, 1].set_ylabel("Rental Count (cnt)")

    sns.scatterplot(data=df, x="hum", y="cnt", hue="yr", alpha=0.65, ax=axes[1, 0])
    axes[1, 0].set_title("Normalized Humidity (hum) vs. cnt")
    axes[1, 0].set_xlabel("Normalized Humidity (hum / 100)")
    axes[1, 0].set_ylabel("Rental Count (cnt)")

    sns.scatterplot(data=df, x="windspeed", y="cnt", hue="yr", alpha=0.65, ax=axes[1, 1])
    axes[1, 1].set_title("Normalized Wind Speed (windspeed) vs. cnt")
    axes[1, 1].set_xlabel("Normalized Wind Speed (windspeed / 67)")
    axes[1, 1].set_ylabel("Rental Count (cnt)")

    fig.tight_layout()
    p6 = figures_dir / "06_weather_impact.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_files.append(p6.as_posix())

    # 7. Correlation heatmap (predictors + target cnt, excluding instant, casual, registered)
    corr_cols = [
        "season",
        "yr",
        "mnth",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "cnt",
    ]
    corr_matrix = df[corr_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix (Candidate Predictors & Target cnt; Leakage Excluded)")
    fig.tight_layout()
    p7 = figures_dir / "07_correlation_heatmap.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved_files.append(p7.as_posix())

    # 8. Outliers (normalized weather boxplots) and seasonality / autocorrelation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    melted = df[["temp", "atemp", "hum", "windspeed"]].melt(var_name="Feature", value_name="Normalized Value")
    sns.boxplot(data=melted, x="Feature", y="Normalized Value", ax=axes[0], color="#fdd0a2")
    axes[0].set_title("Normalized Weather Features (Outlier Inspection)")
    axes[0].set_xlabel("Weather Feature")
    axes[0].set_ylabel("Normalized Value [0, 1]")

    lags = list(range(1, 31))
    acf_vals = [float(df["cnt"].autocorr(lag=k)) for k in lags]
    axes[1].bar(lags, acf_vals, color="#4292c6")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Sample Autocorrelation of Daily cnt (Lags 1–30 Days)")
    axes[1].set_xlabel("Lag (Days)")
    axes[1].set_ylabel("Pearson Autocorrelation")
    fig.tight_layout()
    p8 = figures_dir / "08_outliers_and_seasonality.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved_files.append(p8.as_posix())

    return saved_files


def run_eda_pipeline(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Execute read-only validation, feature audit, numeric EDA, and plotting.

    Args:
        config_path: Path to the centralized YAML configuration file.

    Returns:
        Full EDA summary dictionary saved to ``reports/eda_summary.json``.
    """
    cfg = load_config(config_path)
    reports_dir = cfg.reports.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_dataset(granularity="daily", config_path=config_path, parse_dates=True, sort_chronologically=False)

    # Validation & Feature Audit
    validation_report = validate_dataset(df_raw, config=cfg)
    save_validation_report(validation_report, reports_dir / "validation_report.json")

    audit_df = build_feature_audit_table(df_raw, config=cfg)
    save_feature_audit(audit_df, reports_dir / "feature_audit.csv")

    # Sort copy purely for time-series EDA calculations (never modifying raw file)
    df = df_raw.sort_values(cfg.dataset.date_column, kind="mergesort").reset_index(drop=True)

    # 1. Descriptive statistics
    numeric_df = df.select_dtypes(include=["number"])
    desc = numeric_df.describe().T
    desc["skew"] = numeric_df.skew()
    desc["kurtosis"] = numeric_df.kurtosis()
    desc.index.name = "feature"
    desc_path = reports_dir / "eda_descriptive_stats.csv"
    desc.to_csv(desc_path)

    # 2. Target distribution
    cnt_series = df["cnt"].astype(float)
    q1_cnt = float(cnt_series.quantile(0.25))
    q3_cnt = float(cnt_series.quantile(0.75))
    min_row = df.loc[df["cnt"].idxmin()]
    max_row = df.loc[df["cnt"].idxmax()]

    # 3. Time trend & observational 80/20 split boundary
    split_idx = int(len(df) * cfg.split.train_ratio)
    train_obs = df.iloc[:split_idx]
    test_obs = df.iloc[split_idx:]
    yr_stats = (
        df.groupby("yr")["cnt"]
        .agg(["count", "mean", "median", "std", "sum"])
        .to_dict(orient="index")
    )
    mean_2011 = float(yr_stats[0]["mean"])
    mean_2012 = float(yr_stats[1]["mean"])
    yoy_growth_pct = ((mean_2012 - mean_2011) / mean_2011) * 100.0

    # 4. Monthly pattern
    monthly_stats = (
        df.groupby("mnth")["cnt"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .to_dict(orient="index")
    )
    peak_month = int(max(monthly_stats, key=lambda m: monthly_stats[m]["mean"]))
    trough_month = int(min(monthly_stats, key=lambda m: monthly_stats[m]["mean"]))

    # 5. Weekday pattern
    weekday_stats = {
        _SEASON_LABELS.get(k, _WEEKDAY_LABELS[k]) if False else _WEEKDAY_LABELS[int(k)]: {
            "weekday_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("weekday")["cnt"].agg(["count", "mean", "median", "std"]).iterrows()
    }

    # 6. Working day vs Weekend vs Holiday
    day_cat = np.where(
        df["holiday"] == 1,
        "holiday",
        np.where(df["workingday"] == 1, "workingday", "weekend_non_holiday"),
    )
    day_cat_stats = (
        pd.DataFrame({"category": day_cat, "cnt": df["cnt"]})
        .groupby("category")["cnt"]
        .agg(["count", "mean", "median", "std"])
        .to_dict(orient="index")
    )
    workingday_binary_stats = df.groupby("workingday")["cnt"].agg(["count", "mean", "median", "std"]).to_dict(orient="index")
    holiday_binary_stats = df.groupby("holiday")["cnt"].agg(["count", "mean", "median", "std"]).to_dict(orient="index")

    # 7. Weather condition impact
    weather_stats = {
        _WEATHER_LABELS[int(k)]: {
            "weathersit_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("weathersit")["cnt"].agg(["count", "mean", "median", "min", "max"]).iterrows()
    }

    # 8. Correlations
    predictor_cols = [
        c for c in numeric_df.columns
        if c not in set(cfg.dataset.excluded_columns) | {cfg.dataset.target_column}
    ]
    corr_with_cnt = {
        str(col): float(df[col].corr(df["cnt"]))
        for col in predictor_cols
    }
    sorted_corr_with_cnt = dict(
        sorted(corr_with_cnt.items(), key=lambda kv: abs(kv[1]), reverse=True)
    )
    temp_atemp_corr = float(df["temp"].corr(df["atemp"]))

    # 9. Outliers
    outlier_summary = {
        col: _compute_iqr_outliers(df, col)
        for col in ("cnt", "temp", "atemp", "hum", "windspeed")
    }

    # 10. Seasonality & Autocorrelation
    season_stats = {
        _SEASON_LABELS[int(k)]: {
            "season_code": int(k),
            **{stat: float(val) if stat != "count" else int(val) for stat, val in row.items()},
        }
        for k, row in df.groupby("season")["cnt"].agg(["count", "mean", "median", "std"]).iterrows()
    }
    autocorrelations = {
        f"lag_{lag}": float(df["cnt"].autocorr(lag=lag))
        for lag in (1, 2, 3, 7, 14, 21, 30, 365)
    }

    figures = _generate_figures(df, cfg.reports.figures_dir, cfg.split.train_ratio)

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
