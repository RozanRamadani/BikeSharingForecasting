"""Bike Sharing Forecasting — Aplikasi Web Akademik Streamlit (UAS Praktikum ML 2026/2027).

Terintegrasi langsung dengan facade backend Python (`python.aplikasi.api`) tanpa
menduplikasi preprocessing atau memicu pelatihan ulang model dari antarmuka UI.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from python.aplikasi import api
from python.aplikasi.ui_service import (
    SCENARIO_CATALOG,
    SEASON_LABELS,
    WEATHERSIT_LABELS,
    build_evaluation_table,
    build_simulation_window,
    display_model_name,
    format_scenario_label,
    get_dataset_overview,
    get_pca_variance_summary,
    get_saved_actual_vs_predicted,
    get_scenario_detail,
    get_validation_recommendations,
    min_required_rows_for_scenario,
    parse_uploaded_csv,
    run_horizon_prediction,
)

# Palet visual konsisten (selaras dengan .streamlit/config.toml)
PRIMARY_BLUE = "#1E40AF"
ACCENT_TEAL = "#0F766E"
ACCENT_ORANGE = "#D97706"
ACCENT_SLATE = "#475569"
ACCENT_RED = "#DC2626"

st.set_page_config(
    page_title="Bike Sharing Forecasting — UAS ML 2026/2027",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS minimal & bersih untuk konsistensi tipografi dan kartu
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    h1 {
        color: #0F172A;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    h2, h3 {
        color: #1E293B;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.32rem;
        font-weight: 700;
        color: #0F172A;
    }
    .hero-banner {
        background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
        border: 1px solid #BFDBFE;
        border-left: 5px solid #1E40AF;
        border-radius: 10px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 1.2rem;
    }
    .hero-banner h4 {
        margin: 0 0 0.35rem 0;
        color: #1E3A8A;
        font-size: 1.05rem;
    }
    .hero-banner p {
        margin: 0;
        color: #334155;
        font-size: 0.94rem;
        line-height: 1.5;
    }
    .prediction-card {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 5px solid #0F766E;
        border-radius: 10px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


@st.cache_data(show_spinner=False)
def _cached_pca_summary() -> dict:
    return get_pca_variance_summary()


@st.cache_resource(show_spinner="Memuat model bundle & pipeline preprocessing...")
def _cached_load_bundle(horizon: str, scenario_id: int) -> dict:
    return api.load_best_model(horizon=horizon, scenario_id=scenario_id)  # type: ignore[arg-type]


def _style_axes(ax: plt.Axes) -> None:
    """Terapkan gaya grafik Matplotlib yang bersih dan rendah noise visual."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _render_sidebar() -> tuple[str, int, str, bool]:
    """Tampilkan navigasi sidebar serta pemilih horizon dan skenario global."""
    st.sidebar.markdown("## 🚲 Bike Sharing Forecasting")
    st.sidebar.caption("UAS Praktikum Machine Learning 2026/2027 · Bagian III: Prediksi/Regresi")
    st.sidebar.divider()

    page_options = [
        "Dashboard",
        "Prediksi",
        "Evaluasi Model",
        "Rekomendasi Model Terbaik",
    ]
    qp = st.query_params
    default_page = qp.get("page", "Dashboard")
    page_idx = page_options.index(default_page) if default_page in page_options else 0

    page = st.sidebar.radio(
        "Navigasi Halaman",
        options=page_options,
        index=page_idx,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Konfigurasi Prediksi")

    horizon_options = ["daily", "weekly"]
    default_horizon = qp.get("horizon", "daily")
    horizon_idx = horizon_options.index(default_horizon) if default_horizon in horizon_options else 0

    horizon_choice = st.sidebar.radio(
        "Horizon Prediksi",
        options=horizon_options,
        format_func=lambda h: (
            "Daily Prediction (1 Hari)"
            if h == "daily"
            else "Weekly Prediction (Total 7 Hari)"
        ),
        index=horizon_idx,
    )

    scenario_ids = sorted(SCENARIO_CATALOG.keys())
    try:
        default_sid = int(qp.get("scenario", "1"))
    except ValueError:
        default_sid = 1
    sid_idx = scenario_ids.index(default_sid) if default_sid in scenario_ids else 0

    scenario_id = st.sidebar.selectbox(
        "Skenario Model (1–6)",
        options=scenario_ids,
        format_func=lambda sid: format_scenario_label(
            sid,
            SCENARIO_CATALOG[sid]["model_name"],
            SCENARIO_CATALOG[sid]["use_pca"],
        ),
        index=sid_idx,
    )

    autorun = str(qp.get("autorun", "0")).lower() in ("1", "true", "yes")

    st.sidebar.divider()
    with st.sidebar.container(border=True):
        st.markdown("**Standar Pipeline UAS**")
        st.markdown(
            "- **Split:** Chronological 80/20\n"
            "- **Scaler:** `MinMaxScaler` (train-only)\n"
            "- **PCA:** 95% variance (29 → 11 PC)\n"
            "- **Anti-Leakage:** `casual`, `registered`, `instant` dihapus\n"
            "- **Seleksi Terbaik:** Validation RMSE"
        )
    return horizon_choice, int(scenario_id), page, autorun


def _render_dashboard(overview: dict, recs: dict, pca_info: dict) -> None:
    """Halaman A: Dashboard ringkasan dataset, tren historis, dan 6 skenario."""
    st.title("🚲 Bike Sharing Forecasting")
    st.markdown(
        """
        <div class="hero-banner">
            <h4>Sistem Prediksi Permintaan Penyewaan Sepeda Harian & Mingguan</h4>
            <p>
                Dashboard analitik untuk <strong>UAS Praktikum Machine Learning 2026/2027 (Bagian III: Prediksi/Regresi)</strong>.
                Membandingkan performa <strong>LSTM Sederhana</strong>, <strong>LSTM Bertingkat</strong>, dan
                <strong>Random Forest Regression</strong> (tanpa &amp; dengan <strong>PCA</strong>) pada
                <strong>UCI Bike Sharing Dataset (<code>day.csv</code>)</strong> dengan normalisasi
                <strong>MinMaxScaler</strong> dan pembagian kronologis bebas <em>data leakage</em>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Total Observasi Harian",
            f"{overview['row_count']:,} hari",
            delta="2011-01-01 s.d. 2012-12-31",
            delta_color="off",
            border=True,
            help="731 hari kalender berurutan tanpa jeda tanggal pada data/raw/day.csv.",
        )
    with c2:
        st.metric(
            "Rata-rata Penyewaan (cnt)",
            f"{overview['target_stats']['target_mean']:,.1f} / hari",
            delta=f"Rentang {int(overview['target_stats']['target_min']):,}–{int(overview['target_stats']['target_max']):,}",
            delta_color="off",
            border=True,
            help="Target prediksi cnt adalah total penyewaan harian (casual + registered).",
        )
    with c3:
        st.metric(
            "Kualitas Data & Scaling",
            "MinMaxScaler",
            delta=f"0 NaN raw · {overview['hum_zero_anomaly']} anomali hum=0",
            delta_color="off",
            border=True,
            help="Anomali hum=0 (2011-03-10) diimputasi median Inner Train; MinMaxScaler di-fit train-only.",
        )
    with c4:
        st.metric(
            "Ekstraksi Fitur (PCA)",
            f"{pca_info['n_features_before_pca']} → {pca_info['pca_n_components']} PC",
            delta=f"{pca_info['pca_cumulative_explained_variance'] * 100:.2f}% varians",
            delta_color="off",
            border=True,
            help="PCA (threshold 95%) diterapkan setelah MinMaxScaler pada Skenario 3, 4, dan 6.",
        )

    st.divider()
    left, right = st.columns([1.05, 1.35])

    with left:
        with st.container(border=True):
            st.subheader("Informasi Dataset & Desain Eksperimen")
            st.markdown(
                """
                - **Dataset:** UCI Bike Sharing Dataset (`day.csv`, `16` kolom mentah)
                - **Target (`cnt`):**
                  - **Daily Prediction:** jumlah penyewaan **1 hari berikutnya** (`cnt[t + 1]`).
                  - **Weekly Prediction:** **total kumulatif 7 hari berikutnya** (`sum(cnt[t+1:t+8])`).
                - **Pembagian Kronologis (80% / 20%):**
                  - **Inner Train:** `467` hari (`2011-01-01` s.d. `2012-04-11`) — *exclusive fit split*
                  - **Validation:** `117` hari (`2012-04-12` s.d. `2012-08-06`) — *tuning & seleksi model*
                  - **Test:** `147` hari (`2012-08-07` s.d. `2012-12-31`) — *evaluasi akhir terisolasi*
                - **Pencegahan Data Leakage:** Kolom `casual`, `registered`, dan `instant` dihapus sebelum pembentukan 24 fitur kausal (29 fitur terkodekan).
                - **Total Tuning:** `96` trials (`6` LSTM Sederhana, `6` LSTM Bertingkat, `12` Random Forest per kombinasi).
                """
            )

    with right:
        with st.container(border=True):
            st.subheader("Tren Historis `cnt` & Pembagian Kronologis 80/20")
            df_plot = overview["df"].copy()
            df_plot["dteday"] = pd.to_datetime(df_plot["dteday"])
            df_plot["ma14"] = df_plot["cnt"].rolling(14, min_periods=1).mean()
            bounds = pca_info["split_boundaries"]
            val_start = pd.to_datetime(bounds["validation"]["start_date"])
            test_start = pd.to_datetime(bounds["test"]["start_date"])

            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            ax.plot(df_plot["dteday"], df_plot["cnt"], color="#93C5FD", linewidth=1.0, alpha=0.85, label="Aktual Harian (cnt)")
            ax.plot(df_plot["dteday"], df_plot["ma14"], color=PRIMARY_BLUE, linewidth=2.0, label="Moving Average 14 Hari")
            ax.axvspan(val_start, test_start, color="#FEF3C7", alpha=0.45, label="Validation (117 hari)")
            ax.axvspan(test_start, df_plot["dteday"].max(), color="#FEE2E2", alpha=0.40, label="Test (147 hari)")
            ax.axvline(val_start, color=ACCENT_ORANGE, linestyle="--", linewidth=1.2)
            ax.axvline(test_start, color=ACCENT_RED, linestyle="--", linewidth=1.2)
            ax.set_ylabel("Jumlah Penyewaan (cnt)")
            ax.set_xlabel("Tanggal")
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            _style_axes(ax)
            ax.legend(loc="upper left", fontsize=8, frameon=True)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
                "Algoritma": d_row["Model"],
                "PCA": d_row["PCA"],
                "Dimensi Fitur": int(d_row["Fitur"]),
                "Daily Val RMSE": float(d_row["Val RMSE"]),
                "Daily Test RMSE": float(d_row["Test RMSE"]),
                "Weekly Val RMSE": float(w_row["Val RMSE"]),
                "Weekly Test RMSE": float(w_row["Test RMSE"]),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(
        summary_df.style.format(
            {
                "Daily Val RMSE": "{:,.2f}",
                "Daily Test RMSE": "{:,.2f}",
                "Weekly Val RMSE": "{:,.2f}",
                "Weekly Test RMSE": "{:,.2f}",
            }
        ).highlight_min(subset=["Daily Val RMSE", "Weekly Val RMSE"], color="#DCFCE7"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Sorotan hijau menandai Validation RMSE terendah (kriteria pemilihan model terbaik tanpa bias).")

    st.divider()
    st.subheader("Rekomendasi Model Terbaik Saat Ini (Unbiased Validation Selection)")
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        d_best = recs["daily"]
        d_name = display_model_name(str(d_best["model"]["name"]))
        with st.container(border=True):
            st.markdown(f"**🏆 Daily Prediction Terbaik: Skenario {d_best['scenario_id']} — {d_name}**")
            st.caption(f"Feature Extraction: {'Dengan PCA (11 PC)' if d_best['scenario']['use_pca'] else 'Tanpa PCA (29 fitur)'} · Scaler: MinMaxScaler")
            m1, m2, m3 = st.columns(3)
            m1.metric("Val RMSE", f"{d_best['validation_metrics']['rmse']:,.2f}")
            m2.metric("Test RMSE", f"{d_best['metrics']['rmse']:,.2f}")
            m3.metric("Test MAE", f"{d_best['metrics']['mae']:,.2f}")
    with rec_col2:
        w_best = recs["weekly"]
        w_name = display_model_name(str(w_best["model"]["name"]))
        with st.container(border=True):
            st.markdown(f"**🏆 Weekly Prediction Terbaik: Skenario {w_best['scenario_id']} — {w_name}**")
            st.caption(f"Feature Extraction: {'Dengan PCA (11 PC)' if w_best['scenario']['use_pca'] else 'Tanpa PCA (29 fitur)'} · Scaler: MinMaxScaler")
            m1, m2, m3 = st.columns(3)
            m1.metric("Val RMSE", f"{w_best['validation_metrics']['rmse']:,.2f}")
            m2.metric("Test RMSE", f"{w_best['metrics']['rmse']:,.2f}")
            m3.metric("Test MAE", f"{w_best['metrics']['mae']:,.2f}")


def _render_prediction_page(overview: dict, horizon: str, scenario_id: int, autorun: bool = False) -> None:
    """Halaman B/C/D: Detail model terpilih, input simulasi/backtesting/CSV, dan hasil prediksi."""
    is_daily = horizon == "daily"
    horizon_title = (
        "Daily Prediction (1 Hari Berikutnya)"
        if is_daily
        else "Weekly Prediction (Total 7 Hari Berikutnya)"
    )
    st.title(f"🔮 Prediksi — {horizon_title}")

    detail = get_scenario_detail(horizon=horizon, scenario_id=scenario_id)  # type: ignore[arg-type]
    sc = detail["scenario"]
    mdl = detail["model"]
    mdl_disp = display_model_name(str(mdl["name"]))
    prep = detail["preprocessing"]
    val_m = detail["split_metrics"]["val"]
    test_m = detail["metrics"]

    st.caption(f"Model Aktif: **{format_scenario_label(scenario_id, mdl_disp, bool(sc['use_pca']))}** (ubah horizon atau skenario melalui panel sidebar kiri)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Algoritma", mdl_disp, border=True)
    c2.metric(
        "PCA",
        f"Ya ({prep['pca_n_components']} PC)" if sc["use_pca"] else "Tidak (29 fitur)",
        border=True,
    )
    c3.metric("Scaler", prep.get("scaler", "MinMaxScaler"), border=True)
    c4.metric("Validation RMSE", f"{val_m['rmse']:,.2f}", border=True)
    c5.metric("Test RMSE", f"{test_m['rmse']:,.2f}", border=True)

    with st.expander("Lihat Detail Metrik Evaluasi & Hyperparameter Model Terpilih", expanded=False):
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Metrik Validation (Pemilihan Model & Tuning):**")
            st.json(
                {
                    "val_mse": round(val_m["mse"], 2),
                    "val_rmse": round(val_m["rmse"], 2),
                    "val_mae": round(val_m["mae"], 2),
                    "val_mape_pct": round(val_m["mape"], 2) if val_m.get("mape") is not None else None,
                    "val_smape_pct": round(val_m["smape"], 2),
                }
            )
            st.markdown("**Metrik Testing (Evaluasi Independen):**")
            st.json(
                {
                    "test_mse": round(test_m["mse"], 2),
                    "test_rmse": round(test_m["rmse"], 2),
                    "test_mae": round(test_m["mae"], 2),
                    "test_mape_pct": round(test_m["mape"], 2) if test_m.get("mape") is not None else None,
                    "test_smape_pct": round(test_m["smape"], 2),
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
        "Mode Input Prediksi",
        options=[
            "Simulasi Jendela Historis (Live Forecast)",
            "Backtesting Test Split Kronologis (20% Data Uji)",
            "Unggah Data Historis CSV Sendiri",
        ],
        horizontal=True,
    )

    df_all: pd.DataFrame = overview["df"]
    bundle = _cached_load_bundle(horizon, scenario_id)

    if input_mode == "Simulasi Jendela Historis (Live Forecast)":
        with st.container(border=True):
            st.markdown(
                f"Model ini memerlukan minimal **{min_rows} hari observasi historis kronologis** "
                f"untuk membentuk fitur lag (14 hari) dan jendela sekuens. Pilih tanggal origin (`t`) "
                f"dan sesuaikan parameter cuaca/kalender hari origin jika ingin melakukan simulasi skenario."
            )
            valid_dates = pd.to_datetime(df_all["dteday"]).iloc[min_rows - 1 :].dt.strftime("%Y-%m-%d").tolist()
            selected_origin = st.selectbox(
                "Tanggal Origin Prediksi (t)",
                options=valid_dates,
                index=len(valid_dates) - 1,
                help="Prediksi akan menghitung permintaan setelah tanggal origin ini (t+1 untuk Daily, atau t+1..t+7 untuk Weekly).",
            )
            base_row = df_all[pd.to_datetime(df_all["dteday"]).dt.strftime("%Y-%m-%d") == selected_origin].iloc[0]

            ic1, ic2, ic3, ic4 = st.columns(4)
            temp_val = ic1.slider(
                "Suhu (`temp`, skala 0–1)",
                0.0,
                1.0,
                float(base_row["temp"]),
                0.01,
                help="Suhu ternormalisasi UCI (nilai × 41 °C).",
            )
            ic1.caption(f"≈ {temp_val * 41.0:.1f} °C")

            atemp_val = ic2.slider(
                "Suhu Terasa (`atemp`, skala 0–1)",
                0.0,
                1.0,
                float(base_row["atemp"]),
                0.01,
                help="Suhu terasa ternormalisasi UCI (nilai × 50 °C).",
            )
            ic2.caption(f"≈ {atemp_val * 50.0:.1f} °C")

            hum_val = ic3.slider(
                "Kelembapan (`hum`, skala 0–1)",
                0.01,
                1.0,
                float(max(base_row["hum"], 0.01)),
                0.01,
                help="Kelembapan relatif ternormalisasi UCI (nilai × 100%).",
            )
            ic3.caption(f"≈ {hum_val * 100.0:.0f}%")

            wind_val = ic4.slider(
                "Kecepatan Angin (`windspeed`)",
                0.0,
                1.0,
                float(base_row["windspeed"]),
                0.01,
                help="Kecepatan angin ternormalisasi UCI (nilai × 67 km/jam).",
            )
            ic4.caption(f"≈ {wind_val * 67.0:.1f} km/jam")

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
                "Status Hari (`workingday`)",
                options=[0, 1],
                index=int(base_row["workingday"]),
                format_func=lambda v: "1 - Hari Kerja" if v == 1 else "0 - Akhir Pekan / Libur",
            )
            cnt_origin_val = ic8.number_input(
                "Penyewaan Hari Origin (`cnt`)",
                min_value=0,
                max_value=20000,
                value=int(base_row["cnt"]),
                step=50,
            )

        if st.button("🚀 Jalankan Prediksi", type="primary", use_container_width=True) or autorun:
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
                _display_prediction_result(result, horizon, sim_window=sim_window, overview=overview)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Gagal menjalankan prediksi: {exc}")

    elif input_mode == "Backtesting Test Split Kronologis (20% Data Uji)":
        st.markdown(
            "Menjalankan inference langsung pada seluruh split **Test Kronologis (20% data terakhir: `2012-08-07` s.d. `2012-12-31`)** "
            "menggunakan pipeline `MinMaxScaler` (+ PCA jika aktif) dan model bundle tersimpan."
        )
        if st.button("📊 Jalankan Backtesting Test Split", type="primary", use_container_width=True):
            try:
                result = run_horizon_prediction(
                    horizon=horizon,  # type: ignore[arg-type]
                    scenario_id=scenario_id,
                    input_data=None,
                    model_bundle=bundle,
                )
                _display_prediction_result(result, horizon, overview=overview)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Gagal menjalankan evaluasi test split: {exc}")

    else:
        st.markdown(
            f"Unggah file CSV data harian kronologis (minimal **{min_rows} baris** tanpa duplikat tanggal) "
            f"berisi kolom: `dteday, season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed, cnt`. "
            f"Kolom `instant`, `casual`, dan `registered` (jika ada) otomatis dibuang oleh backend."
        )
        template_df = df_all.tail(max(min_rows, 28)).drop(columns=["instant", "casual", "registered"])
        st.download_button(
            "⬇️ Unduh Template CSV (28 Hari Terakhir)",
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
                    _display_prediction_result(result, horizon, overview=overview)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                st.error(f"Validasi input CSV gagal: {exc}")


def _display_prediction_result(
    result: dict,
    horizon: str,
    sim_window: pd.DataFrame | None = None,
    overview: dict | None = None,
) -> None:
    """Tampilkan kartu metrik hasil prediksi, interpretasi kontekstual, grafik, dan unduhan CSV."""
    summary = result["inference_summary"]
    latest = summary["latest_prediction"]
    pred_val = float(latest["predicted_cnt"])
    is_daily = horizon == "daily"

    unit_badge = (
        "Prediksi Harian — Jumlah Penyewaan 1 Hari Berikutnya (cnt[t+1])"
        if is_daily
        else "Prediksi Mingguan — Total Kumulatif Penyewaan 7 Hari Berikutnya (sum cnt[t+1..t+7])"
    )
    st.success(f"**Jenis Hasil:** {unit_badge}")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Hasil Prediksi (`cnt`)", f"{pred_val:,.0f} sepeda", border=True)
    r2.metric("Origin Prediksi (t)", latest["forecast_origin"], border=True)
    period_display = (
        latest["target_period"]
        if is_daily
        else f"{latest['target_start_date']} s.d. {latest['target_end_date'][5:]}"
    )
    r3.metric("Periode Target", period_display, border=True)
    r4.metric("Waktu Inference Live", f"{summary['live_inference_time_sec']:.4f} s", border=True)

    hist_mean_daily = float(overview["target_stats"]["target_mean"]) if overview else 4504.35
    if is_daily:
        pct_vs_avg = ((pred_val - hist_mean_daily) / hist_mean_daily) * 100.0
        direction = "di atas" if pct_vs_avg >= 0 else "di bawah"
        st.info(
            f"**Interpretasi Hasil:** Model memproyeksikan permintaan sekitar **{pred_val:,.0f} penyewaan sepeda** "
            f"untuk tanggal **{latest['target_period']}** ({abs(pct_vs_avg):.1f}% {direction} rata-rata historis harian "
            f"{hist_mean_daily:,.0f} sepeda/hari)."
        )
    else:
        avg_per_day = pred_val / 7.0
        hist_mean_weekly = hist_mean_daily * 7.0
        pct_vs_avg = ((pred_val - hist_mean_weekly) / hist_mean_weekly) * 100.0
        direction = "di atas" if pct_vs_avg >= 0 else "di bawah"
        st.info(
            f"**Interpretasi Hasil:** Nilai **{pred_val:,.0f} sepeda** merupakan **total kumulatif selama 7 hari penuh** "
            f"(`{latest['target_period']}`), setara rata-rata **~{avg_per_day:,.0f} sepeda/hari** "
            f"({abs(pct_vs_avg):.1f}% {direction} rata-rata historis mingguan {hist_mean_weekly:,.0f} sepeda/minggu)."
        )

    avp = result.get("actual_vs_predicted")
    if avp:
        avp_df = pd.DataFrame(avp)
        avp_df["target_start_date"] = pd.to_datetime(avp_df["target_start_date"])

        st.subheader("Grafik Aktual vs. Prediksi pada Data Uji")
        fig, ax = plt.subplots(figsize=(11, 4.0))
        ax.plot(avp_df["target_start_date"], avp_df["actual_cnt"], label="Aktual (cnt)", color=PRIMARY_BLUE, linewidth=2.0)
        ax.plot(
            avp_df["target_start_date"],
            avp_df["predicted_cnt"],
            label="Prediksi (cnt)",
            color=ACCENT_ORANGE,
            linestyle="--",
            linewidth=1.8,
        )
        ax.set_title(f"Aktual vs. Prediksi — Skenario {result['scenario']['scenario_id']} ({'Daily 1-Hari' if is_daily else 'Weekly Total 7-Hari'})")
        ax.set_xlabel("Tanggal Mulai Target")
        ax.set_ylabel("Jumlah Penyewaan (cnt)")
        _style_axes(ax)
        ax.legend(frameon=True)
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
        if sim_window is not None and not sim_window.empty:
            st.subheader("Konteks Historis & Titik Prediksi")
            hist_dates = pd.to_datetime(sim_window["dteday"])
            hist_cnt = sim_window["cnt"].astype(float)
            fig, ax = plt.subplots(figsize=(10.5, 3.6))
            ax.plot(hist_dates, hist_cnt, marker="o", markersize=3.5, color=PRIMARY_BLUE, linewidth=1.8, label="Historis Harian (cnt)")
            target_dt = pd.to_datetime(latest["target_start_date"])
            if is_daily:
                ax.scatter([target_dt], [pred_val], color=ACCENT_TEAL, s=110, zorder=5, label=f"Prediksi Daily ({pred_val:,.0f})")
                ax.plot([hist_dates.iloc[-1], target_dt], [hist_cnt.iloc[-1], pred_val], linestyle="--", color=ACCENT_TEAL, linewidth=1.6)
                ax.set_title(f"Konteks {len(sim_window)} Hari Historis → Prediksi 1 Hari Berikutnya ({latest['target_period']})")
            else:
                avg_daily = pred_val / 7.0
                end_dt = pd.to_datetime(latest["target_end_date"])
                ax.axvspan(target_dt, end_dt, color="#CCFBF1", alpha=0.75, label=f"Periode Target 7 Hari (Total: {pred_val:,.0f})")
                ax.hlines(avg_daily, xmin=target_dt, xmax=end_dt, colors=ACCENT_TEAL, linestyles="--", linewidth=2.4, label=f"Rata-rata/hari (≈ {avg_daily:,.0f})")
                ax.set_title(f"Konteks {len(sim_window)} Hari Historis → Prediksi Total 7 Hari ({latest['target_period']})")
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Penyewaan Harian (cnt)")
            _style_axes(ax)
            ax.legend(loc="best", frameon=True, fontsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        pred_df = pd.DataFrame(result["predictions"])
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Unduh Hasil Prediksi (CSV)",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name=f"prediksi_live_{horizon}_skenario_{result['scenario']['scenario_id']}.csv",
            mime="text/csv",
        )


def _annotate_bars(ax: plt.Axes, fmt: str = "{:,.0f}") -> None:
    """Tambahkan label nilai ringkas di atas puncak tiap batang grafik."""
    for patch in ax.patches:
        h = patch.get_height()
        if np.isfinite(h):
            ax.annotate(
                fmt.format(h),
                (patch.get_x() + patch.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=7.5,
                xytext=(0, 3),
                textcoords="offset points",
                color="#1E293B",
            )


def _render_evaluation_page(pca_info: dict) -> None:
    """Halaman E: Tabel evaluasi 6 skenario, grafik perbandingan, dan analisis PCA."""
    st.title("📊 Evaluasi Model — Enam Skenario Eksperimen")
    st.markdown(
        "Seluruh metrik berasal dari eksperimen aktual menggunakan **`MinMaxScaler` (train-only)**, "
        "**Chronological 80/20 Split**, dan **96 hyperparameter tuning trials**. "
        "Metrik **Validation** dan **Testing** dipisahkan secara transparan."
    )

    tab_daily, tab_weekly, tab_pca = st.tabs(
        [
            "Daily Prediction (1 Hari)",
            "Weekly Prediction (Total 7 Hari)",
            "Analisis PCA & Efisiensi Komputasi",
        ]
    )

    for tab, horizon_key, title in [
        (tab_daily, "daily", "Daily Prediction — 1 Hari Berikutnya (Test n = 147)"),
        (tab_weekly, "weekly", "Weekly Prediction — Total 7 Hari Berikutnya (Test n = 141)"),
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
                ).highlight_min(subset=["Val RMSE", "Test RMSE", "Test MAE"], color="#DCFCE7"),
                use_container_width=True,
                hide_index=True,
            )

            if horizon_key == "daily":
                st.caption(
                    "ℹ️ Catatan MAPE Daily: Tingginya MAPE harian dipengaruhi 1 kejadian ekstrem (`2012-10-29`, Hurricane Sandy, `cnt = 22`) "
                    "yang tetap dipertahankan tanpa penghapusan data (anti-cherry-picking). sMAPE disajikan sebagai metrik persentase pendamping."
                )

            labels = [
                f"S{r.Skenario}\n{r.Model.replace(' Regression', '')}\n({'PCA' if r.Use_PCA else 'No PCA'})"
                for r in df_eval.itertuples()
            ]
            x = np.arange(len(labels))
            colors = [PRIMARY_BLUE if not p else ACCENT_ORANGE for p in df_eval["Use_PCA"]]

            c_left, c_right = st.columns(2)
            with c_left:
                fig, ax = plt.subplots(figsize=(6.8, 4.1))
                width = 0.38
                ax.bar(x - width / 2, df_eval["Val RMSE"], width=width, label="Validation RMSE", color=PRIMARY_BLUE)
                ax.bar(x + width / 2, df_eval["Test RMSE"], width=width, label="Test RMSE", color=ACCENT_ORANGE)
                ax.set_title(f"Validation vs. Test RMSE ({horizon_key.capitalize()})")
                ax.set_ylabel("RMSE (cnt)")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                _style_axes(ax)
                ax.legend(frameon=True, fontsize=8.5)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_right:
                fig, ax = plt.subplots(figsize=(6.8, 4.1))
                ax.bar(x, df_eval["Test MAE"], color=colors)
                ax.set_title(f"Test MAE Enam Skenario ({horizon_key.capitalize()})")
                ax.set_ylabel("MAE (cnt)")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                _style_axes(ax)
                _annotate_bars(ax, fmt="{:,.0f}")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            c_left2, c_right2 = st.columns(2)
            with c_left2:
                fig, ax = plt.subplots(figsize=(6.8, 3.8))
                ax.bar(x, df_eval["Train Time (s)"], color=ACCENT_TEAL)
                ax.set_title(f"Training Time di CPU ({horizon_key.capitalize()})")
                ax.set_ylabel("Detik")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                _style_axes(ax)
                _annotate_bars(ax, fmt="{:.2f}s")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_right2:
                fig, ax = plt.subplots(figsize=(6.8, 3.8))
                ax.bar(x, df_eval["Testing Time (s)"], color=ACCENT_SLATE)
                ax.set_title(f"Testing / Inference Time di CPU ({horizon_key.capitalize()})")
                ax.set_ylabel("Detik")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                _style_axes(ax)
                _annotate_bars(ax, fmt="{:.4f}s")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.subheader(f"Grafik Aktual vs. Prediksi pada Test Set ({horizon_key.capitalize()})")
            best_val_sid = int(df_eval.sort_values("Val RMSE").iloc[0]["Skenario"])
            rf_rows = df_eval[df_eval["Skenario"].isin([5, 6])].sort_values("Val RMSE")
            best_rf_sid = int(rf_rows.iloc[0]["Skenario"])

            avp_best = get_saved_actual_vs_predicted(horizon_key, best_val_sid)  # type: ignore[arg-type]
            avp_rf = get_saved_actual_vs_predicted(horizon_key, best_rf_sid)  # type: ignore[arg-type]

            fig, ax = plt.subplots(figsize=(12.5, 4.0))
            ax.plot(avp_best["target_start_date"], avp_best["actual_cnt"], label="Aktual (cnt)", color="#0F172A", linewidth=2.0)
            ax.plot(
                avp_best["target_start_date"],
                avp_best["predicted_cnt"],
                label=f"Model Terbaik Validasi (S{best_val_sid}: {SCENARIO_CATALOG[best_val_sid]['model_name']}, PCA={'Ya' if SCENARIO_CATALOG[best_val_sid]['use_pca'] else 'Tidak'})",
                color=PRIMARY_BLUE,
                linestyle="--",
                linewidth=1.9,
            )
            ax.plot(
                avp_rf["target_start_date"],
                avp_rf["predicted_cnt"],
                label=f"Pembanding Random Forest Terbaik (S{best_rf_sid}: PCA={'Ya' if SCENARIO_CATALOG[best_rf_sid]['use_pca'] else 'Tidak'})",
                color=ACCENT_ORANGE,
                linestyle="-.",
                linewidth=1.6,
            )
            ax.set_title(f"Perbandingan Aktual vs. Prediksi — Test Split ({'Daily 1-Hari' if horizon_key == 'daily' else 'Weekly Total 7-Hari'})")
            ax.set_xlabel("Tanggal Mulai Target")
            ax.set_ylabel("Jumlah Penyewaan (cnt)")
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            _style_axes(ax)
            ax.legend(loc="best", frameon=True, fontsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab_pca:
        st.subheader("Explained Variance PCA (Setelah MinMaxScaler, Train-Only)")
        ratios = np.array(pca_info["pca_explained_variance_ratio"], dtype=float) * 100.0
        cum_var = np.cumsum(ratios)
        pcs = [f"PC{i}" for i in range(1, len(ratios) + 1)]

        fig, ax1 = plt.subplots(figsize=(10.5, 4.0))
        ax1.bar(pcs, ratios, color=PRIMARY_BLUE, alpha=0.85, label="Varians Individual (%)")
        ax1.set_ylabel("Explained Variance per Komponen (%)", color=PRIMARY_BLUE)
        ax1.set_xlabel("Komponen Utama (Principal Components)")
        _style_axes(ax1)
        _annotate_bars(ax1, fmt="{:.1f}%")

        ax2 = ax1.twinx()
        ax2.plot(pcs, cum_var, color=ACCENT_ORANGE, marker="o", linewidth=2.2, label="Varians Kumulatif (%)")
        ax2.axhline(95.0, color=ACCENT_RED, linestyle="--", linewidth=1.2, label="Threshold 95%")
        ax2.set_ylabel("Cumulative Explained Variance (%)", color=ACCENT_ORANGE)
        ax2.set_ylim(0, 105)
        ax2.spines["top"].set_visible(False)

        ax1.set_title(
            f"PCA Explained Variance: {pca_info['n_features_before_pca']} Fitur → "
            f"{pca_info['pca_n_components']} Komponen ({pca_info['pca_cumulative_explained_variance'] * 100:.2f}%)"
        )
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()
        st.subheader("Dampak PCA vs. Tanpa PCA pada Setiap Algoritma")
        raw_eval = _cached_eval_raw()
        for h_key, h_label in [("daily", "Daily Prediction"), ("weekly", "Weekly Prediction")]:
            st.markdown(f"**{h_label}**")
            pca_rows = raw_eval.get("pca_comparison", {}).get(h_key, [])
            if pca_rows:
                pca_df = pd.DataFrame(pca_rows)
                pca_df["model_name"] = pca_df["model_name"].map(display_model_name)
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
                            "better_variant": "Test RMSE Lebih Rendah",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_recommendations_page(recs: dict) -> None:
    """Halaman F: Rekomendasi model terbaik berbasis Validation RMSE."""
    st.title("🏆 Rekomendasi Model Terbaik")
    st.markdown(
        """
        <div class="hero-banner">
            <h4>Prinsip Pemilihan Model Tanpa Bias (Unbiased Validation Selection)</h4>
            <p>
                Model terbaik untuk <strong>Daily Prediction</strong> dan <strong>Weekly Prediction</strong> dipilih
                secara terpisah berdasarkan <strong>Validation RMSE terendah (<code>selection_split="val"</code>)</strong>,
                bukan berdasarkan hasil testing, untuk menghindari <em>selection bias</em> dan menjaga integritas evaluasi akhir pada data uji.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rationale_map = {
        "daily": (
            "Skenario 1 (LSTM Sederhana Tanpa PCA) mencatat Validation RMSE terendah (1.044,01) di antara seluruh 6 skenario harian, "
            "sekaligus terkonfirmasi mencapai Test RMSE terendah (1.273,17) dan Test MAE terendah (951,62). "
            "Mempertahankan seluruh 29 fitur kausal pada arsitektur 1 lapis LSTM memberikan sinyal jangka sangat pendek (t+1) paling akurat tanpa overfitting."
        ),
        "weekly": (
            "Skenario 3 (LSTM Sederhana Dengan PCA) mencatat Validation RMSE terendah (3.253,41) untuk agregasi 7 hari berikutnya, "
            "mengungguli seluruh model lain pada split validasi dengan dimensi masukan lebih ringkas (11 komponen utama, 95,72% varians) "
            "dan durasi pelatihan cepat (6,59 detik). Pada data uji, performanya tetap sangat kompetitif (Test RMSE 7.369,47; MAPE 19,73%)."
        ),
    }

    col_d, col_w = st.columns(2)
    for col, horizon_key, heading, unit_text in [
        (col_d, "daily", "Daily Prediction (1 Hari Berikutnya)", "jumlah penyewaan 1 hari"),
        (col_w, "weekly", "Weekly Prediction (Total 7 Hari Berikutnya)", "total kumulatif penyewaan 7 hari"),
    ]:
        best = recs[horizon_key]
        sc = best["scenario"]
        mdl = best["model"]
        mdl_disp = display_model_name(str(mdl["name"]))
        val_m = best["validation_metrics"]
        test_m = best["metrics"]
        prep = best["preprocessing"]

        with col:
            with st.container(border=True):
                st.subheader(heading)
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <h4 style="margin:0 0 0.3rem 0; color:#065F46;">
                            Skenario {best['scenario_id']} — {mdl_disp} ({'Dengan PCA' if sc['use_pca'] else 'Tanpa PCA'})
                        </h4>
                        <p style="margin:0; color:#1E293B; font-size:0.9rem;">
                            <strong>Fitur:</strong> {prep['n_features_after_pca']} dimensi ·
                            <strong>Scaler:</strong> {prep.get('scaler', 'MinMaxScaler')} ·
                            <strong>Target:</strong> {unit_text}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Alasan Rekomendasi:** {rationale_map[horizon_key]}")

                m1, m2 = st.columns(2)
                m1.metric("Validation RMSE (Kriteria)", f"{val_m['rmse']:,.2f}", border=True)
                m2.metric("Validation MAE", f"{val_m['mae']:,.2f}", border=True)

                m3, m4 = st.columns(2)
                m3.metric("Test RMSE (Evaluasi Akhir)", f"{test_m['rmse']:,.2f}", border=True)
                m4.metric("Test MAE", f"{test_m['mae']:,.2f}", border=True)

                m5, m6 = st.columns(2)
                m5.metric("Test MSE", f"{test_m['mse']:,.0f}", border=True)
                m6.metric("Test sMAPE", f"{test_m['smape']:.2f}%", border=True)

                m7, m8 = st.columns(2)
                m7.metric("Training Time (CPU)", f"{test_m['train_time_sec']:.4f} s", border=True)
                m8.metric("Testing Time (CPU)", f"{test_m['inference_time_sec']:.4f} s", border=True)

                with st.expander(f"Hyperparameter Terbaik ({horizon_key.capitalize()})"):
                    st.json(mdl["hyperparameters"])

    st.divider()
    st.subheader("Peringkat Lengkap Enam Skenario Berdasarkan Validation RMSE")
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown("**Peringkat Daily Prediction**")
        d_rank = _cached_eval_table("daily").sort_values("Val RMSE").reset_index(drop=True)
        d_rank.index = d_rank.index + 1
        st.dataframe(
            d_rank[["Skenario", "Model", "PCA", "Val RMSE", "Test RMSE", "Test MAE"]].style.format(
                {"Val RMSE": "{:,.2f}", "Test RMSE": "{:,.2f}", "Test MAE": "{:,.2f}"}
            ).highlight_min(subset=["Val RMSE"], color="#DCFCE7"),
            use_container_width=True,
        )
    with r_col2:
        st.markdown("**Peringkat Weekly Prediction**")
        w_rank = _cached_eval_table("weekly").sort_values("Val RMSE").reset_index(drop=True)
        w_rank.index = w_rank.index + 1
        st.dataframe(
            w_rank[["Skenario", "Model", "PCA", "Val RMSE", "Test RMSE", "Test MAE"]].style.format(
                {"Val RMSE": "{:,.2f}", "Test RMSE": "{:,.2f}", "Test MAE": "{:,.2f}"}
            ).highlight_min(subset=["Val RMSE"], color="#DCFCE7"),
            use_container_width=True,
        )


def main() -> None:
    """Titik masuk utama aplikasi Streamlit (`streamlit run main.py`)."""
    horizon, scenario_id, page, autorun = _render_sidebar()

    try:
        overview = _cached_dataset_overview()
        recs = _cached_recommendations()
        pca_info = _cached_pca_summary()
    except Exception as exc:
        st.error(
            f"Gagal memuat data atau hasil evaluasi backend: {exc}\n\n"
            "Pastikan eksperimen telah dijalankan (`python -m python.evaluasi.evaluasi_skenario`)."
        )
        return

    if page == "Dashboard":
        _render_dashboard(overview, recs, pca_info)
    elif page == "Prediksi":
        _render_prediction_page(overview, horizon, scenario_id, autorun=autorun)
    elif page == "Evaluasi Model":
        _render_evaluation_page(pca_info)
    elif page == "Rekomendasi Model Terbaik":
        _render_recommendations_page(recs)


if __name__ == "__main__":
    main()
