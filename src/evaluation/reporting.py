"""Comparative metrics export and Actual-vs-Predicted plotting for all 6 scenarios."""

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

logger = logging.getLogger(__name__)


def _flatten_result_row(res: dict[str, Any]) -> dict[str, Any]:
    """Flatten a scenario-horizon result dict into a tabular CSV row."""
    sc = res["scenario"]
    m_test = res["metrics"]
    m_train = res["split_metrics"]["train"]
    m_val = res["split_metrics"]["val"]
    ov = res["overfitting_summary"]
    prep = res["preprocessing"]
    return {
        "scenario_id": sc["scenario_id"],
        "horizon": sc["horizon"],
        "model_name": res["model"]["name"],
        "model_family": res["model"]["family"],
        "use_pca": sc["use_pca"],
        "n_features": prep["n_features_after_pca"],
        "input_representation": sc["input_representation"],
        "train_mse": m_train["mse"],
        "train_rmse": m_train["rmse"],
        "train_mae": m_train["mae"],
        "val_mse": m_val["mse"],
        "val_rmse": m_val["rmse"],
        "val_mae": m_val["mae"],
        "val_mape": m_val["mape"],
        "val_smape": m_val["smape"],
        "test_mse": m_test["mse"],
        "test_rmse": m_test["rmse"],
        "test_mae": m_test["mae"],
        "test_mape": m_test["mape"],
        "test_smape": m_test["smape"],
        "train_time_sec": m_test["train_time_sec"],
        "inference_time_sec": m_test["inference_time_sec"],
        "tuning_time_sec": res["tuning"]["tuning_time_sec"],
        "val_to_train_rmse_ratio": ov["val_to_train_rmse_ratio"],
        "test_to_train_rmse_ratio": ov["test_to_train_rmse_ratio"],
        "best_hyperparameters": json.dumps(res["model"]["hyperparameters"]),
    }


def _compute_pca_comparison(df_horizon: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare non-PCA vs PCA test metrics per model family within a single horizon."""
    comparisons: list[dict[str, Any]] = []
    for family in ("simple_lstm", "stacked_lstm", "random_forest"):
        sub = df_horizon[df_horizon["model_family"] == family]
        no_pca = sub[sub["use_pca"] == False]  # noqa: E712
        with_pca = sub[sub["use_pca"] == True]  # noqa: E712
        if no_pca.empty or with_pca.empty:
            continue
        r0 = no_pca.iloc[0]
        r1 = with_pca.iloc[0]
        comparisons.append(
            {
                "horizon": str(r0["horizon"]),
                "model_family": family,
                "model_name": str(r0["model_name"]),
                "no_pca_rmse": float(r0["test_rmse"]),
                "pca_rmse": float(r1["test_rmse"]),
                "rmse_diff_pca_minus_no_pca": float(r1["test_rmse"] - r0["test_rmse"]),
                "no_pca_mae": float(r0["test_mae"]),
                "pca_mae": float(r1["test_mae"]),
                "no_pca_train_time_sec": float(r0["train_time_sec"]),
                "pca_train_time_sec": float(r1["train_time_sec"]),
                "better_variant": "PCA" if float(r1["test_rmse"]) < float(r0["test_rmse"]) else "No-PCA",
            }
        )
    return comparisons


def _plot_horizon_comparison(
    df_h: pd.DataFrame,
    horizon: str,
    out_path: Path,
) -> None:
    """Plot RMSE, MAE, sMAPE, and CPU train/inference times across Scenarios 1–6."""
    sns.set_theme(style="whitegrid", context="notebook")
    ordered = df_h.sort_values("scenario_id").copy()
    labels = [
        f"S{int(r.scenario_id)}: {r.model_name.replace(' Regressor', '')}\n({'PCA' if r.use_pca else 'No PCA'})"
        for r in ordered.itertuples()
    ]
    colors = ["#4c72b0" if not p else "#dd8452" for p in ordered["use_pca"]]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(labels))

    axes[0, 0].bar(x, ordered["test_rmse"], color=colors)
    axes[0, 0].set_title(f"{horizon.capitalize()} Forecasting — Test RMSE (cnt)")
    axes[0, 0].set_ylabel("RMSE")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, fontsize=8)

    axes[0, 1].bar(x, ordered["test_mae"], color=colors)
    axes[0, 1].set_title(f"{horizon.capitalize()} Forecasting — Test MAE (cnt)")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels, fontsize=8)

    axes[1, 0].bar(x, ordered["test_smape"], color=colors)
    axes[1, 0].set_title(f"{horizon.capitalize()} Forecasting — Test sMAPE (%)")
    axes[1, 0].set_ylabel("sMAPE (%)")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, fontsize=8)

    width = 0.38
    axes[1, 1].bar(x - width / 2, ordered["train_time_sec"], width=width, label="Train Time (s)", color="#55a868")
    axes[1, 1].bar(x + width / 2, ordered["inference_time_sec"], width=width, label="Inference Time (s)", color="#c44e52")
    axes[1, 1].set_title(f"{horizon.capitalize()} Forecasting — CPU Wall-Clock Timings")
    axes[1, 1].set_ylabel("Seconds")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, fontsize=8)
    axes[1, 1].legend()

    fig.suptitle(f"Scenarios 1–6 Benchmark ({horizon.capitalize()} Horizon, CPU-only)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_actual_vs_predicted(
    horizon_results: list[dict[str, Any]],
    horizon: str,
    out_path: Path,
) -> None:
    """Plot Actual vs. Predicted and Residuals for top LSTM and top Random Forest on test set."""
    if not horizon_results:
        return
    sns.set_theme(style="whitegrid", context="notebook")

    sorted_all = sorted(horizon_results, key=lambda r: float(r["split_metrics"]["val"]["rmse"]))
    best_overall = sorted_all[0]
    lstm_cands = [r for r in sorted_all if r["model"]["family"] != "random_forest"]
    rf_cands = [r for r in sorted_all if r["model"]["family"] == "random_forest"]
    best_lstm = lstm_cands[0] if lstm_cands else best_overall
    best_rf = rf_cands[0] if rf_cands else best_overall

    avp_best = best_overall["actual_vs_predicted"]
    dates = pd.to_datetime([row["target_start_date"] for row in avp_best])
    actual = np.array([row["actual_cnt"] for row in avp_best], dtype=float)
    pred_best = np.array([row["predicted_cnt"] for row in avp_best], dtype=float)
    residuals_best = actual - pred_best

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), sharex=False)

    axes[0].plot(dates, actual, label="Actual cnt", color="#1f77b4", linewidth=2.0)
    if best_lstm is not None:
        pred_lstm = np.array([row["predicted_cnt"] for row in best_lstm["actual_vs_predicted"]], dtype=float)
        axes[0].plot(
            dates,
            pred_lstm,
            label=f"Best LSTM (S{best_lstm['scenario']['scenario_id']} {best_lstm['model']['name']}, PCA={best_lstm['scenario']['use_pca']}, RMSE={best_lstm['metrics']['rmse']:.1f})",
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.6,
        )
    if best_rf is not None:
        pred_rf = np.array([row["predicted_cnt"] for row in best_rf["actual_vs_predicted"]], dtype=float)
        axes[0].plot(
            dates,
            pred_rf,
            label=f"Best RF (S{best_rf['scenario']['scenario_id']} {best_rf['model']['name']}, PCA={best_rf['scenario']['use_pca']}, RMSE={best_rf['metrics']['rmse']:.1f})",
            color="#2ca02c",
            linestyle="-.",
            linewidth=1.6,
        )

    axes[0].set_title(f"{horizon.capitalize()} Test Set: Actual vs. Predicted Rental Count (cnt)")
    axes[0].set_ylabel("cnt")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].legend(loc="best")

    axes[1].plot(dates, residuals_best, color="#d62728", linewidth=1.3, label=f"Residual (Actual - Predicted) for Best S{best_overall['scenario']['scenario_id']}")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title(f"{horizon.capitalize()} Test Residuals — Best Model (Scenario {best_overall['scenario']['scenario_id']})")
    axes[1].set_xlabel("Target Start Date")
    axes[1].set_ylabel("Residual (cnt)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].legend(loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_experiment_reports(
    results: list[dict[str, Any]],
    metrics_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Any]:
    """Export CSV/JSON metric tables, PCA comparisons, best-model picks, and figures."""
    m_dir = Path(metrics_dir)
    f_dir = Path(figures_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    rows = [_flatten_result_row(r) for r in results]
    df_all = pd.DataFrame(rows)

    best_by_horizon: dict[str, Any] = {}
    retrospective_best_by_horizon: dict[str, Any] = {}
    pca_comparison: dict[str, list[dict[str, Any]]] = {}
    generated_files: list[str] = []

    for horizon in ("daily", "weekly"):
        df_h = df_all[df_all["horizon"] == horizon].sort_values("scenario_id")
        if df_h.empty:
            continue

        csv_path = m_dir / f"experiment_results_{horizon}.csv"
        df_h.to_csv(csv_path, index=False)
        generated_files.append(csv_path.as_posix())

        pca_comparison[horizon] = _compute_pca_comparison(df_h)

        # Unbiased model selection strictly via Validation RMSE
        best_val_row = df_h.sort_values("val_rmse").iloc[0]
        best_by_horizon[horizon] = {
            "scenario_id": int(best_val_row["scenario_id"]),
            "model_name": str(best_val_row["model_name"]),
            "model_family": str(best_val_row["model_family"]),
            "use_pca": bool(best_val_row["use_pca"]),
            "selection_split": "val",
            "selection_basis": "unbiased_validation_selection",
            "val_rmse": float(best_val_row["val_rmse"]),
            "val_mae": float(best_val_row["val_mae"]),
            "test_mse": float(best_val_row["test_mse"]),
            "test_rmse": float(best_val_row["test_rmse"]),
            "test_mae": float(best_val_row["test_mae"]),
            "test_mape": float(best_val_row["test_mape"]) if pd.notna(best_val_row["test_mape"]) else None,
            "test_smape": float(best_val_row["test_smape"]),
        }

        # Retrospective test-set leader (for post-hoc comparison only, never used for selection)
        best_test_row = df_h.sort_values("test_rmse").iloc[0]
        retrospective_best_by_horizon[horizon] = {
            "scenario_id": int(best_test_row["scenario_id"]),
            "model_name": str(best_test_row["model_name"]),
            "model_family": str(best_test_row["model_family"]),
            "use_pca": bool(best_test_row["use_pca"]),
            "selection_split": "test",
            "selection_basis": "retrospective_test_evaluation",
            "val_rmse": float(best_test_row["val_rmse"]),
            "test_rmse": float(best_test_row["test_rmse"]),
            "test_mae": float(best_test_row["test_mae"]),
            "test_mape": float(best_test_row["test_mape"]) if pd.notna(best_test_row["test_mape"]) else None,
            "test_smape": float(best_test_row["test_smape"]),
        }

        fig_comp = f_dir / (
            "09_scenario_comparison_daily.png" if horizon == "daily" else "10_scenario_comparison_weekly.png"
        )
        _plot_horizon_comparison(df_h, horizon=horizon, out_path=fig_comp)
        generated_files.append(fig_comp.as_posix())

        h_results = [r for r in results if r["scenario"]["horizon"] == horizon]
        fig_avp = f_dir / (
            "11_actual_vs_predicted_daily.png" if horizon == "daily" else "12_actual_vs_predicted_weekly.png"
        )
        _plot_actual_vs_predicted(h_results, horizon=horizon, out_path=fig_avp)
        generated_files.append(fig_avp.as_posix())

    tuning_summary = [
        {
            "scenario_id": r["scenario"]["scenario_id"],
            "horizon": r["scenario"]["horizon"],
            "model": r["model"]["name"],
            "use_pca": r["scenario"]["use_pca"],
            "best_hyperparameters": r["model"]["hyperparameters"],
            "tuning_time_sec": r["tuning"]["tuning_time_sec"],
            "num_trials": len(r["tuning"]["trials"]),
            "trials": r["tuning"]["trials"],
        }
        for r in results
    ]

    tuning_path = m_dir / "tuning_summary.json"
    with tuning_path.open("w", encoding="utf-8") as fh:
        json.dump(tuning_summary, fh, indent=2)
    generated_files.append(tuning_path.as_posix())

    # Strip verbose per-day series from main summary JSON? Keep full structured results so
    # get_evaluation_results() works completely without retraining.
    all_payload = {
        "best_by_horizon": best_by_horizon,
        "retrospective_best_by_horizon": retrospective_best_by_horizon,
        "pca_comparison": pca_comparison,
        "scenarios": [
            {k: v for k, v in r.items()} for r in results
        ],
        "generated_files": generated_files,
    }

    all_json_path = m_dir / "experiment_results_all.json"
    with all_json_path.open("w", encoding="utf-8") as fh:
        json.dump(all_payload, fh, indent=2)
    generated_files.append(all_json_path.as_posix())

    logger.info("Exported experiment metrics and figures to %s and %s", m_dir, f_dir)
    return all_payload
