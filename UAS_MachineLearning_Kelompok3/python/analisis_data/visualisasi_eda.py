"""Visualisasi Eksplorasi Data (8 grafik diagnostik EDA untuk UCI Bike Sharing)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path, train_ratio: float) -> list[str]:
    """Hasilkan dan simpan 8 grafik eksplorasi data (distribusi, tren, pola, cuaca, korelasi, ACF)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[str] = []

    # 1. Distribusi target cnt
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

    # 2. Tren deret waktu & batas split 80/20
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

    # 3. Pola bulanan 2011 vs 2012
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

    # 4. Pola hari dalam seminggu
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

    # 5. Hari kerja vs akhir pekan vs libur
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

    # 6. Pengaruh kondisi cuaca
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

    # 7. Heatmap korelasi (tanpa casual, registered, instant)
    corr_cols = [
        "season", "yr", "mnth", "holiday", "weekday", "workingday",
        "weathersit", "temp", "atemp", "hum", "windspeed", "cnt",
    ]
    corr_matrix = df[corr_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Pearson Correlation Matrix (Candidate Predictors & Target cnt; Leakage Excluded)")
    fig.tight_layout()
    p7 = figures_dir / "07_correlation_heatmap.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved_files.append(p7.as_posix())

    # 8. Outlier cuaca & autokorelasi cnt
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
