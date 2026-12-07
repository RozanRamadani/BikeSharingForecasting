"""Bike Sharing Forecasting — Streamlit Web Application.

Integrates directly with the verified Python backend facade (`src.api`) without
duplicating preprocessing or triggering model retraining from the UI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import src.api as api
from src.ui_service import (
    SCENARIO_CATALOG,
    SEASON_LABELS,
    WEATHERSIT_LABELS,
    build_evaluation_table,
    build_simulation_window,
    format_scenario_label,
    get_dataset_overview,
    get_scenario_detail,
    get_validation_recommendations,
    min_required_rows_for_scenario,
    parse_uploaded_csv,
    run_horizon_prediction,
)

st.set_page_config(
    page_title="Bike Sharing Forecasting — UAS ML 2026/2027",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_dataset_overview() -> dict:
    return get_dataset_overview()


@st.cache_data(show_spinner=False)
def _cached_eval_table(horizon: str) -> pd.DataFrame:
    return build_evaluation_table(horizon=horizon)  # type: ignore[arg-type]


@st.cache_data(show_spinner=False)
def _cached_recommendations() -> dict:
    return get_validation_recommendations()


@st.cache_data(show_spinner=False)
def _cached_eval_raw() -> dict:
    return api.get_evaluation_results()


@st.cache_resource(show_spinner="Memuat model bundle & pipeline preprocessing...")
def _cached_load_bundle(horizon: str, scenario_id: int) -> dict:
    return api.load_best_model(horizon=horizon, scenario_id=scenario_id)  # type: ignore[arg-type]


def _render_sidebar() -> tuple[str, int, str]:
    """Render sidebar navigation and global prediction/model selectors."""
    st.sidebar.title("🚲 Bike Sharing Forecasting")
    st.sidebar.caption("UAS Praktikum Machine Learning 2026/2027")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigasi Halaman",
        options=[
            "Dashboard",
            "Prediksi",
            "Evaluasi Model",
            "Rekomendasi Model Terbaik",
        ],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Pengaturan Prediksi & Model")

    horizon_choice = st.sidebar.radio(
        "Horizon Prediksi",
        options=["daily", "weekly"],
        format_func=lambda h: (
            "Daily Prediction (1 Hari Berikutnya)"
            if h == "daily"
            else "Weekly Prediction (Total 7 Hari Berikutnya)"
        ),
        index=0,
    )

    scenario_ids = sorted(SCENARIO_CATALOG.keys())
    scenario_id = st.sidebar.selectbox(
        "Skenario Model (1–6)",
        options=scenario_ids,
        format_func=lambda sid: format_scenario_label(
            sid,
            SCENARIO_CATALOG[sid]["model_name"],
            SCENARIO_CATALOG[sid]["use_pca"],
        ),
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.info(
        "**Alur Pipeline UAS:**\n"
        "- Split Kronologis: **80% Train / 20% Test**\n"
        "- Feature Scaling: **MinMaxScaler** (Train-only)\n"
        "- Feature Extraction: **PCA** (Skenario 3, 4, 6)\n"
        "- Anti-Leakage: `casual`, `registered`, `instant` dihapus\n"
        "- Model Terbaik: Dipilih via **Validation RMSE**"
    )
    return horizon_choice, int(scenario_id), page


def _render_dashboard(overview: dict, recs: dict) -> None:
    """Render Section A: Project overview, dataset summary, and 6-scenario summary."""
    st.title("🚲 Bike Sharing Forecasting")
    st.markdown(
        """
        Aplikasi prediksi jumlah penyewaan sepeda (`cnt`) berbasis **Deep Learning (Simple LSTM & Stacked LSTM)**
        dan **Machine Learning (Random Forest Regressor)** dengan integrasi penuh ke backend Python (`src.api`).
        Proyek ini dikembangkan untuk **UAS Praktikum Machine Learning 2026/2027 — Bagian III: Prediksi/Regresi (LSTM)**.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Observasi Harian", f"{overview['row_count']:,} hari")
    col2.metric("Rentang Tanggal", f"{overview['date_min']} s.d. {overview['date_max']}")
    col3.metric("Missing Value Raw", f"{overview['total_missing']} (Anomali hum=0: {overview['hum_zero_anomaly']})")
    col4.metric("Rata-rata Penyewaan (`cnt`)", f"{overview['target_stats']['target_mean']:,.1f} / hari")

    st.divider()
    left, right = st.columns([1.2, 1.0])

    with left:
        st.subheader("Informasi Dataset (UCI Bike Sharing — `day.csv`)")
        st.markdown(
            f"""
            - **Sumber Dataset:** UCI Machine Learning Repository (Dataset C — Bike Sharing Dataset)
            - **Target Variable:** `cnt` (jumlah total penyewaan sepeda harian; rentang `{int(overview['target_stats']['target_min']):,}` – `{int(overview['target_stats']['target_max']):,}`)
            - **Pembagian Data:** Chronological Split **80% Training (`584` hari: `467` Inner Train + `117` Validation) / 20% Testing (`147` hari)** tanpa pengacakan urutan waktu.
            - **Pencegahan Data Leakage:** Kolom `casual`, `registered` (pembentuk langsung `cnt = casual + registered`), dan `instant` dihapus sebelum feature engineering. Seluruh fitur lag, rolling mean, `MinMaxScaler`, dan `PCA` di-fit hanya pada data Inner Train.
            - **Dua Horizon Prediksi:**
              1. **Daily Prediction:** Prediksi jumlah penyewaan untuk **1 hari berikutnya** (`cnt[t + 1]`).
              2. **Weekly Prediction:** Prediksi **total kumulatif penyewaan selama 7 hari berikutnya** (`sum(cnt[t+1 : t+8])`).
            """
        )

    with right:
        st.subheader("Tren Historis Jumlah Penyewaan (`cnt`)")
        df_plot = overview["df"][["dteday", "cnt"]].set_index("dteday")
        st.line_chart(df_plot, y="cnt", height=290)

    st.divider()
    st.subheader("Ringkasan Enam Skenario Eksperimen UAS")
    daily_df = _cached_eval_table("daily")
    weekly_df = _cached_eval_table("weekly")

    summary_rows = []
    for sid in sorted(SCENARIO_CATALOG.keys()):
        d_row = daily_df[daily_df["Skenario"] == sid].iloc[0]
        w_row = weekly_df[weekly_df["Skenario"] == sid].iloc[0]
        summary_rows.append(
            {
                "Skenario": sid,
                "Model": d_row["Model"],
                "PCA": d_row["PCA"],
                "Scaler": d_row["Scaler"],
                "Dimensi Fitur": int(d_row["Fitur"]),
                "Daily Val RMSE": round(float(d_row["Val RMSE"]), 2),
                "Daily Test RMSE": round(float(d_row["Test RMSE"]), 2),
                "Weekly Val RMSE": round(float(w_row["Val RMSE"]), 2),
                "Weekly Test RMSE": round(float(w_row["Test RMSE"]), 2),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Ringkasan Rekomendasi Model Terbaik (Berdasarkan Validation RMSE)")
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        d_best = recs["daily"]
        st.success(
            f"**Daily Prediction Terbaik:** Skenario {d_best['scenario_id']} — "
            f"{d_best['model']['name']} ({'Dengan PCA' if d_best['scenario']['use_pca'] else 'Tanpa PCA'})\n\n"
            f"- Validation RMSE: **{d_best['validation_metrics']['rmse']:,.2f}**\n"
            f"- Test RMSE: **{d_best['metrics']['rmse']:,.2f}** | Test MAE: **{d_best['metrics']['mae']:,.2f}**"
        )
    with rec_col2:
        w_best = recs["weekly"]
        st.success(
            f"**Weekly Prediction Terbaik:** Skenario {w_best['scenario_id']} — "
            f"{w_best['model']['name']} ({'Dengan PCA' if w_best['scenario']['use_pca'] else 'Tanpa PCA'})\n\n"
            f"- Validation RMSE: **{w_best['validation_metrics']['rmse']:,.2f}**\n"
            f"- Test RMSE: **{w_best['metrics']['rmse']:,.2f}** | Test MAE: **{w_best['metrics']['mae']:,.2f}**"
        )


def _render_prediction_page(overview: dict, horizon: str, scenario_id: int) -> None:
    """Render Sections B, C, D: Horizon selector, model details, and live/backtest prediction."""
    horizon_title = "Daily Prediction (1 Hari Berikutnya)" if horizon == "daily" else "Weekly Prediction (Total 7 Hari Berikutnya)"
    st.title(f"🔮 Prediksi — {horizon_title}")

    detail = get_scenario_detail(horizon=horizon, scenario_id=scenario_id)  # type: ignore[arg-type]
    sc = detail["scenario"]
    mdl = detail["model"]
    prep = detail["preprocessing"]
    val_m = detail["split_metrics"]["val"]
    test_m = detail["metrics"]

    # Scenario info banner
    st.subheader(f"Detail Model Terpilih: {format_scenario_label(scenario_id, mdl['name'], bool(sc['use_pca']))}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Algoritma", mdl["name"])
    c2.metric("Feature Extraction (PCA)", f"Ya ({prep['pca_n_components']} PC)" if sc["use_pca"] else f"Tidak ({prep['n_features_after_pca']} fitur)")
    c3.metric("Scaler", prep.get("scaler", "MinMaxScaler"))
    c4.metric("Validation RMSE", f"{val_m['rmse']:,.2f}")
    c5.metric("Test RMSE", f"{test_m['rmse']:,.2f}")

    with st.expander("Lihat Detail Evaluasi & Hyperparameter Model Terpilih", expanded=False):
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Metrik Validation (Pemilihan Model/Tuning):**")
            st.json(
                {
                    "val_mse": round(val_m["mse"], 4),
                    "val_rmse": round(val_m["rmse"], 4),
                    "val_mae": round(val_m["mae"], 4),
                    "val_mape_pct": round(val_m["mape"], 4) if val_m.get("mape") is not None else None,
                    "val_smape_pct": round(val_m["smape"], 4),
                }
            )
            st.markdown("**Metrik Testing (Evaluasi Independen):**")
            st.json(
                {
                    "test_mse": round(test_m["mse"], 4),
                    "test_rmse": round(test_m["rmse"], 4),
                    "test_mae": round(test_m["mae"], 4),
                    "test_mape_pct": round(test_m["mape"], 4) if test_m.get("mape") is not None else None,
                    "test_smape_pct": round(test_m["smape"], 4),
                    "train_time_sec": round(test_m["train_time_sec"], 4),
                    "testing_time_sec": round(test_m["inference_time_sec"], 4),
                }
            )
        with m_right:
            st.markdown("**Konfigurasi & Hyperparameter Terbaik:**")
            st.json(
                {
                    "input_representation": sc["input_representation"],
                    "random_seed": mdl["random_seed"],
                    "hyperparameters": mdl["hyperparameters"],
                    "target_scaling": mdl.get("target_scaling"),
                    "pca_cumulative_explained_variance": prep.get("pca_cumulative_explained_variance"),
                }
            )

    st.divider()
    min_rows = min_required_rows_for_scenario(scenario_id)
    input_mode = st.radio(
        "Pilih Mode Input Prediksi",
        options=[
            "Simulasi Jendela Historis (Prediksi Masa Depan / Origin Terpilih)",
            "Evaluasi Test Split Kronologis (Backtesting 20% Test Set)",
            "Unggah Data Historis CSV Sendiri",
        ],
        horizontal=True,
    )

    df_all: pd.DataFrame = overview["df"]
    bundle = _cached_load_bundle(horizon, scenario_id)

    if input_mode == "Simulasi Jendela Historis (Prediksi Masa Depan / Origin Terpilih)":
        st.markdown(
            f"Model ini memerlukan minimal **{min_rows} hari observasi historis kronologis** "
            f"untuk membentuk fitur lag (14 hari) dan jendela sekuens. Pilih tanggal origin (`t`) "
            f"dan secara opsional sesuaikan kondisi hari terakhir (`t`) untuk menjalankan prediksi."
        )
        valid_dates = pd.to_datetime(df_all["dteday"]).iloc[min_rows - 1 :].dt.strftime("%Y-%m-%d").tolist()
        selected_origin = st.selectbox(
            "Tanggal Origin Prediksi (t)",
            options=valid_dates,
            index=len(valid_dates) - 1,
        )
        base_row = df_all[pd.to_datetime(df_all["dteday"]).dt.strftime("%Y-%m-%d") == selected_origin].iloc[0]

        with st.expander("Opsional: Sesuaikan Input Kondisi Hari Origin (t)", expanded=True):
            ic1, ic2, ic3, ic4 = st.columns(4)
            temp_val = ic1.slider("Suhu Ternormalisasi (`temp`)", 0.0, 1.0, float(base_row["temp"]), 0.01)
            atemp_val = ic2.slider("Suhu Terasa (`atemp`)", 0.0, 1.0, float(base_row["atemp"]), 0.01)
            hum_val = ic3.slider("Kelembapan (`hum`)", 0.01, 1.0, float(max(base_row["hum"], 0.01)), 0.01)
            wind_val = ic4.slider("Kecepatan Angin (`windspeed`)", 0.0, 1.0, float(base_row["windspeed"]), 0.01)

            ic5, ic6, ic7, ic8 = st.columns(4)
            weathersit_val = ic5.selectbox(
                "Kondisi Cuaca (`weathersit`)",
                options=[1, 2, 3, 4],
                index=[1, 2, 3, 4].index(int(base_row["weathersit"])),
                format_func=lambda v: WEATHERSIT_LABELS[v],
            )
            season_val = ic6.selectbox(
                "Musim (`season`)",
                options=[1, 2, 3, 4],
                index=[1, 2, 3, 4].index(int(base_row["season"])),
                format_func=lambda v: SEASON_LABELS[v],
            )
            workingday_val = ic7.selectbox(
                "Hari Kerja (`workingday`)",
                options=[0, 1],
                index=int(base_row["workingday"]),
                format_func=lambda v: "1 - Hari Kerja" if v == 1 else "0 - Akhir Pekan / Libur",
            )
            cnt_origin_val = ic8.number_input(
                "Jumlah Sewa Hari Origin (`cnt`)",
                min_value=0,
                max_value=20000,
                value=int(base_row["cnt"]),
                step=50,
            )

        if st.button("🚀 Jalankan Prediksi", type="primary", use_container_width=True):
            try:
                overrides = {
                    "temp": float(temp_val),
                    "atemp": float(atemp_val),
                    "hum": float(hum_val),
                    "windspeed": float(wind_val),
                    "weathersit": int(weathersit_val),
                    "season": int(season_val),
                    "workingday": int(workingday_val),
                    "cnt": float(cnt_origin_val),
                }
                sim_window = build_simulation_window(
                    base_df=df_all,
                    origin_date=selected_origin,
                    window_length=min_rows,
                    overrides=overrides,
                )
                result = run_horizon_prediction(
                    horizon=horizon,  # type: ignore[arg-type]
                    scenario_id=scenario_id,
                    input_data=sim_window,
                    model_bundle=bundle,
                )
                _display_prediction_result(result, horizon)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Gagal menjalankan prediksi: {exc}")

    elif input_mode == "Evaluasi Test Split Kronologis (Backtesting 20% Test Set)":
        st.markdown(
            "Menjalankan inference langsung pada seluruh split **Test Kronologis (20% data terakhir: `2012-08-07` s.d. `2012-12-31`)** "
            "menggunakan pipeline preprocessing dan model tersimpan, lalu membandingkan prediksi terhadap nilai aktual `cnt`."
        )
        if st.button("📊 Jalankan Backtesting Test Split", type="primary", use_container_width=True):
            try:
                result = run_horizon_prediction(
                    horizon=horizon,  # type: ignore[arg-type]
                    scenario_id=scenario_id,
                    input_data=None,
                    model_bundle=bundle,
                )
                _display_prediction_result(result, horizon)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Gagal menjalankan evaluasi test split: {exc}")

    else:
        st.markdown(
            f"Unggah file CSV data harian kronologis (minimal **{min_rows} baris** tanpa duplikat tanggal) "
            f"yang memuat kolom: `dteday, season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed, cnt`. "
            f"Kolom `instant`, `casual`, dan `registered` (jika ada) akan otomatis dibuang oleh backend."
        )
        template_df = df_all.tail(max(min_rows, 28)).drop(columns=["instant", "casual", "registered"])
        st.download_button(
            "⬇️ Unduh Contoh Template CSV (28 Hari Terakhir)",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_bike_sharing_input.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Unggah File CSV Historis", type=["csv"])
        if uploaded is not None:
            try:
                uploaded_df = parse_uploaded_csv(uploaded.getvalue())
                st.caption(f"Pratinjau data terunggah ({len(uploaded_df)} baris × {uploaded_df.shape[1]} kolom):")
                st.dataframe(uploaded_df.tail(10), use_container_width=True)
                if st.button("🚀 Jalankan Prediksi dari CSV", type="primary", use_container_width=True):
                    result = run_horizon_prediction(
                        horizon=horizon,  # type: ignore[arg-type]
                        scenario_id=scenario_id,
                        input_data=uploaded_df,
                        model_bundle=bundle,
                    )
                    _display_prediction_result(result, horizon)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Validasi input CSV gagal: {exc}")


def _display_prediction_result(result: dict, horizon: str) -> None:
    """Render clear prediction metrics, unit explanation, chart, and download button."""
    summary = result["inference_summary"]
    latest = summary["latest_prediction"]
    is_daily = horizon == "daily"

    unit_badge = (
        "Prediksi Harian — Jumlah Penyewaan 1 Hari Berikutnya (cnt[t+1])"
        if is_daily
        else "Prediksi Mingguan — Total Kumulatif Penyewaan 7 Hari Berikutnya (sum cnt[t+1..t+7])"
    )
    st.success(f"**Jenis Hasil:** {unit_badge}")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Hasil Prediksi Terbaru (`cnt`)", f"{latest['predicted_cnt']:,.0f} sepeda")
    r2.metric("Origin Prediksi (t)", latest["forecast_origin"])
    r3.metric("Periode Target", latest["target_period"])
    r4.metric("Waktu Inference Live", f"{summary['live_inference_time_sec']:.4f} detik")

    if not is_daily:
        st.caption(
            f"ℹ️ Nilai **{latest['predicted_cnt']:,.0f}** adalah **total kumulatif selama 7 hari** "
            f"(setara rata-rata ~**{latest['predicted_cnt'] / 7.0:,.0f}** sepeda/hari)."
        )

    avp = result.get("actual_vs_predicted")
    if avp:
        avp_df = pd.DataFrame(avp)
        avp_df["target_start_date"] = pd.to_datetime(avp_df["target_start_date"])

        st.subheader("Perbandingan Aktual vs. Prediksi")
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(avp_df["target_start_date"], avp_df["actual_cnt"], label="Aktual (cnt)", color="#1f77b4", linewidth=2)
        ax.plot(
            avp_df["target_start_date"],
            avp_df["predicted_cnt"],
            label="Prediksi (cnt)",
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.8,
        )
        ax.set_title(f"Actual vs Predicted ({'Daily 1-Day' if is_daily else 'Weekly 7-Day Total'})")
        ax.set_xlabel("Tanggal Mulai Target")
        ax.set_ylabel("Jumlah Penyewaan (cnt)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Tabel Detail Aktual vs. Prediksi & Residual", expanded=False):
            st.dataframe(avp_df, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Unduh Hasil Prediksi (CSV)",
            data=avp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_prediksi_{horizon}_skenario_{result['scenario']['scenario_id']}.csv",
            mime="text/csv",
        )
    else:
        pred_df = pd.DataFrame(result["predictions"])
        st.subheader("Tabel Hasil Prediksi")
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Unduh Hasil Prediksi (CSV)",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name=f"prediksi_live_{horizon}_skenario_{result['scenario']['scenario_id']}.csv",
            mime="text/csv",
        )


def _render_evaluation_page() -> None:
    """Render Section E: Complete 6-scenario evaluation metrics and comparative charts."""
    st.title("📊 Evaluasi Model (Enam Skenario Eksperimen)")
    st.markdown(
        """
        Seluruh hasil evaluasi berikut berasal langsung dari eksekusi eksperimen aktual menggunakan
        **MinMaxScaler (train-only)**, **Chronological 80/20 Split**, dan **96 hyperparameter tuning trials**.
        Metrik **Validation** dan **Testing** ditampilkan terpisah untuk menjaga validitas metodologis.
        """
    )

    tab_daily, tab_weekly, tab_pca = st.tabs(
        [
            "Daily Prediction (1 Hari)",
            "Weekly Prediction (Total 7 Hari)",
            "Analisis Pengaruh PCA & Waktu Komputasi",
        ]
    )

    for tab, horizon_key, title in [
        (tab_daily, "daily", "Daily Prediction — 1 Hari Berikutnya (Test n=147)"),
        (tab_weekly, "weekly", "Weekly Prediction — Total 7 Hari Berikutnya (Test n=141)"),
    ]:
        with tab:
            st.subheader(title)
            df_eval = _cached_eval_table(horizon_key)

            display_cols = [
                "Skenario",
                "Model",
                "PCA",
                "Fitur",
                "Val RMSE",
                "Test MSE",
                "Test RMSE",
                "Test MAE",
                "Test MAPE (%)",
                "Test sMAPE (%)",
                "Train Time (s)",
                "Testing Time (s)",
            ]
            st.dataframe(
                df_eval[display_cols].style.format(
                    {
                        "Val RMSE": "{:,.2f}",
                        "Test MSE": "{:,.2f}",
                        "Test RMSE": "{:,.2f}",
                        "Test MAE": "{:,.2f}",
                        "Test MAPE (%)": "{:.2f}%",
                        "Test sMAPE (%)": "{:.2f}%",
                        "Train Time (s)": "{:.4f}",
                        "Testing Time (s)": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            if horizon_key == "daily":
                st.caption(
                    "ℹ️ Catatan MAPE Daily: Nilai MAPE harian yang tinggi dipengaruhi oleh 1 hari ekstrem "
                    "(`2012-10-29`, Hurricane Sandy, `cnt = 22`) yang sengaja tetap dipertahankan dalam test set "
                    "untuk menghindari cherry-picking. sMAPE disajikan sebagai metrik persentase pendamping yang stabil."
                )

            c_left, c_right = st.columns(2)
            labels = [f"S{r.Skenario}\n{r.Model.replace(' Regressor', '')}\n({'PCA' if r.Use_PCA else 'No PCA'})" for r in df_eval.itertuples()]
            x = np.arange(len(labels))

            with c_left:
                fig, ax = plt.subplots(figsize=(6.8, 4.2))
                width = 0.36
                ax.bar(x - width / 2, df_eval["Val RMSE"], width=width, label="Validation RMSE", color="#4c72b0")
                ax.bar(x + width / 2, df_eval["Test RMSE"], width=width, label="Test RMSE", color="#dd8452")
                ax.set_title(f"Perbandingan Validation vs Test RMSE ({horizon_key.capitalize()})")
                ax.set_ylabel("RMSE (cnt)")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                ax.grid(axis="y", alpha=0.3)
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_right:
                fig, ax = plt.subplots(figsize=(6.8, 4.2))
                width = 0.36
                ax.bar(x - width / 2, df_eval["Train Time (s)"], width=width, label="Training Time (s)", color="#55a868")
                ax.bar(x + width / 2, df_eval["Testing Time (s)"], width=width, label="Testing Time (s)", color="#c44e52")
                ax.set_title(f"Waktu Komputasi Training vs Testing ({horizon_key.capitalize()})")
                ax.set_ylabel("Detik (CPU)")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                ax.grid(axis="y", alpha=0.3)
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # MAE & sMAPE bar chart
            fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
            colors = ["#4c72b0" if not p else "#dd8452" for p in df_eval["Use_PCA"]]
            axes[0].bar(x, df_eval["Test MAE"], color=colors)
            axes[0].set_title(f"Test MAE per Skenario ({horizon_key.capitalize()})")
            axes[0].set_ylabel("MAE (cnt)")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(labels, fontsize=8)
            axes[0].grid(axis="y", alpha=0.3)

            axes[1].bar(x, df_eval["Test sMAPE (%)"], color=colors)
            axes[1].set_title(f"Test sMAPE (%) per Skenario ({horizon_key.capitalize()})")
            axes[1].set_ylabel("sMAPE (%)")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(labels, fontsize=8)
            axes[1].grid(axis="y", alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab_pca:
        st.subheader("Perbandingan Tanpa PCA vs Dengan PCA (Threshold Variance 95%)")
        raw_eval = _cached_eval_raw()
        for h_key, h_label in [("daily", "Daily Prediction"), ("weekly", "Weekly Prediction")]:
            st.markdown(f"**{h_label}**")
            pca_rows = raw_eval.get("pca_comparison", {}).get(h_key, [])
            if pca_rows:
                pca_df = pd.DataFrame(pca_rows)
                st.dataframe(
                    pca_df[
                        [
                            "model_name",
                            "no_pca_rmse",
                            "pca_rmse",
                            "rmse_diff_pca_minus_no_pca",
                            "no_pca_train_time_sec",
                            "pca_train_time_sec",
                            "better_variant",
                        ]
                    ].rename(
                        columns={
                            "model_name": "Model",
                            "no_pca_rmse": "Test RMSE (Tanpa PCA)",
                            "pca_rmse": "Test RMSE (Dengan PCA)",
                            "rmse_diff_pca_minus_no_pca": "Selisih RMSE (PCA - No PCA)",
                            "no_pca_train_time_sec": "Train Time Tanpa PCA (s)",
                            "pca_train_time_sec": "Train Time Dengan PCA (s)",
                            "better_variant": "Varian Test RMSE Lebih Rendah",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_recommendations_page(recs: dict) -> None:
    """Render Section F: Unbiased validation-based best model recommendations."""
    st.title("🏆 Rekomendasi Model Terbaik")
    st.info(
        "**Metodologi Pemilihan Model:** Model terbaik untuk setiap horizon dipilih secara objektif "
        "berdasarkan **Validation RMSE terendah (`selection_split='val'`)**, bukan berdasarkan hasil "
        "testing, untuk mencegah selection bias terhadap data uji."
    )

    col_d, col_w = st.columns(2)
    for col, horizon_key, heading, unit_text in [
        (col_d, "daily", "Daily Prediction (1 Hari Berikutnya)", "jumlah penyewaan 1 hari"),
        (col_w, "weekly", "Weekly Prediction (Total 7 Hari Berikutnya)", "total kumulatif penyewaan 7 hari"),
    ]:
        best = recs[horizon_key]
        sc = best["scenario"]
        mdl = best["model"]
        val_m = best["validation_metrics"]
        test_m = best["metrics"]
        prep = best["preprocessing"]

        with col:
            st.subheader(heading)
            st.success(
                f"### Skenario {best['scenario_id']} — {mdl['name']}\n"
                f"**Feature Extraction:** {'Dengan PCA (' + str(prep['pca_n_components']) + ' komponen, ' + str(round(prep['pca_cumulative_explained_variance'] * 100, 2)) + '% varians)' if sc['use_pca'] else 'Tanpa PCA (' + str(prep['n_features_after_pca']) + ' fitur)'}\n\n"
                f"**Scaler:** {prep.get('scaler', 'MinMaxScaler')} | **Target:** {unit_text}"
            )
            m1, m2 = st.columns(2)
            m1.metric("Validation RMSE (Kriteria Pilih)", f"{val_m['rmse']:,.2f}")
            m2.metric("Validation MAE", f"{val_m['mae']:,.2f}")

            m3, m4 = st.columns(2)
            m3.metric("Test RMSE (Evaluasi Akhir)", f"{test_m['rmse']:,.2f}")
            m4.metric("Test MAE", f"{test_m['mae']:,.2f}")

            m5, m6 = st.columns(2)
            m5.metric("Test MSE", f"{test_m['mse']:,.2f}")
            m6.metric("Test sMAPE", f"{test_m['smape']:.2f}%")

            m7, m8 = st.columns(2)
            m7.metric("Training Time (CPU)", f"{test_m['train_time_sec']:.4f} s")
            m8.metric("Testing Time (CPU)", f"{test_m['inference_time_sec']:.4f} s")

            with st.expander(f"Hyperparameter Terbaik ({horizon_key.capitalize()})"):
                st.json(mdl["hyperparameters"])

    st.divider()
    st.subheader("Peringkat Lengkap Berdasarkan Validation RMSE")
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown("**Peringkat Daily Prediction**")
        d_rank = _cached_eval_table("daily").sort_values("Val RMSE").reset_index(drop=True)
        d_rank.index = d_rank.index + 1
        st.dataframe(
            d_rank[["Skenario", "Model", "PCA", "Val RMSE", "Test RMSE", "Test MAE"]],
            use_container_width=True,
        )
    with r_col2:
        st.markdown("**Peringkat Weekly Prediction**")
        w_rank = _cached_eval_table("weekly").sort_values("Val RMSE").reset_index(drop=True)
        w_rank.index = w_rank.index + 1
        st.dataframe(
            w_rank[["Skenario", "Model", "PCA", "Val RMSE", "Test RMSE", "Test MAE"]],
            use_container_width=True,
        )


def main() -> None:
    """Application entrypoint."""
    horizon, scenario_id, page = _render_sidebar()

    try:
        overview = _cached_dataset_overview()
        recs = _cached_recommendations()
    except Exception as exc:
        st.error(
            f"Gagal memuat data atau hasil evaluasi backend: {exc}\n\n"
            "Pastikan eksperimen telah dijalankan (`python -m src.pipelines.experiment_runner`)."
        )
        return

    if page == "Dashboard":
        _render_dashboard(overview, recs)
    elif page == "Prediksi":
        _render_prediction_page(overview, horizon, scenario_id)
    elif page == "Evaluasi Model":
        _render_evaluation_page()
    elif page == "Rekomendasi Model Terbaik":
        _render_recommendations_page(recs)


if __name__ == "__main__":
    main()
