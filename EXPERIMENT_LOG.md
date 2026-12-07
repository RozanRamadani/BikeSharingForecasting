# EXPERIMENT_LOG.md — Catatan Eksperimen & Hasil Evaluasi

Dokumen ini mencatat seluruh konfigurasi, perbaikan metodologi, dan hasil aktual eksperimen **Bike Sharing Forecasting** (UAS Praktikum Machine Learning 2026/2027).

---

## 1. Ringkasan Konfigurasi Eksperimen Final (Run: `MinMaxScaler` — 2026-12-07)

- **Branch Git:** `feat/uas-finalization`
- **Dataset:** UCI Bike Sharing Dataset (`data/raw/day.csv`, 731 baris harian, `2011-01-01` s.d. `2012-12-31`, SHA-256 `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be`)
- **Target Variable:** `cnt` (Daily: `cnt[t+1]`; Weekly: `sum(cnt[t+1:t+8])`)
- **Random Seed:** `42` (Python `random`, `numpy`, `tensorflow`/`keras`, `scikit-learn`)
- **Split Strategi:** Chronological 80/20 (Tanpa Shuffling)
  - Inner Train: `467` baris (`0..466`, `2011-01-01`..`2012-04-11`) — *exclusive fit split*
  - Validation: `117` baris (`467..583`, `2012-04-12`..`2012-08-06`) — *tuning, early stopping & model selection*
  - Test: `147` baris (`584..730`, `2012-08-07`..`2012-12-31`) — *held-out evaluation only*
- **Feature Scaling:** `MinMaxScaler(feature_range=(0.0, 1.0))` fitted on Inner Train only (menggantikan `StandardScaler` sebelumnya agar mematuhi ketentuan modul UAS)
- **Target Scaling (LSTM Only):** `TargetScaler` menggunakan `MinMaxScaler(feature_range=(0.0, 1.0), clip=False)` fitted on `y_train` only; prediksi di-*inverse transform* ke skala asli `cnt`
- **PCA (Skenario 3, 4, 6):** `PCA(n_components=0.95, svd_solver="full", random_state=42)` fitted on MinMax-scaled Inner Train only
  - **Dimensi sebelum PCA:** `29` fitur terkodekan
  - **Dimensi setelah PCA:** **`11` komponen utama**
  - **Cumulative Explained Variance:** **`95,7204%` (`0.957204`)**
- **Hyperparameter Tuning:** `96` total trials (`configs/experiments.yaml`: 6 Simple LSTM × 4, 6 Stacked LSTM × 4, 12 Random Forest × 4), dipilih strictly via `argmin(val_rmse)`
- **Environment Eksekusi:** Windows x64, Python `3.12.10`, TensorFlow `2.21.0` (CPU-only), Keras `3.15.1`, scikit-learn `1.9.1`, pandas `3.0.5`, numpy `2.5.2`

---

## 2. Hasil Evaluasi Aktual — Daily Prediction (`cnt[t+1]`, Test `n = 147`)

Sumber: `reports/metrics/experiment_results_daily.csv`

| Scen | Model | PCA | Fitur | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE (%) | Test sMAPE (%) | Train Time (s) | Testing Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Simple LSTM** | No | 29 | **1,044.01** | **1,620,964.49** | **1,273.17** | **951.62** | 211.75 | **20.13** | 15.1964 | 0.0948 |
| 2 | Stacked LSTM | No | 29 | 1,076.94 | 2,224,116.84 | 1,491.35 | 1,177.33 | 219.05 | 24.11 | 11.8602 | 0.0968 |
| 3 | Simple LSTM | Yes | 11 | 1,060.38 | 1,825,749.23 | 1,351.20 | 1,043.68 | 221.62 | 21.67 | 6.8325 | 0.0942 |
| 4 | Stacked LSTM | Yes | 11 | 1,080.50 | 2,081,046.64 | 1,442.58 | 1,121.67 | 221.26 | 23.10 | 11.9645 | 0.0903 |
| 5 | Random Forest Regressor | No | 29 | 1,421.77 | 2,708,975.85 | 1,645.90 | 1,424.89 | **190.62** | 28.38 | 0.2507 | 0.0494 |
| 6 | Random Forest Regressor | Yes | 11 | 1,146.72 | 2,664,028.44 | 1,632.19 | 1,287.57 | 207.62 | 25.45 | 0.2670 | **0.0467** |

- **Model Terbaik (Unbiased Validation Selection — `argmin val_rmse`):** **Skenario 1 — Simple LSTM (Tanpa PCA)** (`Val RMSE = 1,044.01`, `Test RMSE = 1,273.17`).
- **Leader Retrospektif pada Test Set:** **Skenario 1 — Simple LSTM (Tanpa PCA)** (`Test RMSE = 1,273.17`).

---

## 3. Hasil Evaluasi Aktual — Weekly Prediction (`sum(cnt[t+1:t+8])`, Test `n = 141`)

Sumber: `reports/metrics/experiment_results_weekly.csv`

| Scen | Model | PCA | Fitur | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE (%) | Test sMAPE (%) | Train Time (s) | Testing Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Simple LSTM | No | 29 | 3,419.68 | **51,066,101.92** | **7,146.05** | **5,251.50** | **18.91** | **14.83** | 7.5850 | 0.0889 |
| 2 | Stacked LSTM | No | 29 | 3,265.14 | 104,372,157.85 | 10,216.27 | 8,678.24 | 23.84 | 25.88 | 7.5656 | 0.0997 |
| **3** | **Simple LSTM** | **Yes** | **11** | **3,253.41** | 54,309,020.90 | 7,369.47 | 5,782.44 | 19.73 | 16.16 | 6.5913 | 0.0986 |
| 4 | Stacked LSTM | Yes | 11 | 3,295.73 | 56,250,182.45 | 7,500.01 | 6,201.83 | 19.98 | 17.29 | 8.4848 | 0.1112 |
| 5 | Random Forest Regressor | No | 29 | 7,694.24 | 129,839,147.29 | 11,394.70 | 10,140.71 | 26.84 | 27.19 | 0.1451 | **0.0322** |
| 6 | Random Forest Regressor | Yes | 11 | 5,082.24 | 107,552,904.27 | 10,370.77 | 8,727.36 | 26.02 | 22.98 | **0.1399** | 0.0364 |

- **Model Terbaik (Unbiased Validation Selection — `argmin val_rmse`):** **Skenario 3 — Simple LSTM (Dengan PCA)** (`Val RMSE = 3,253.41`, `Test RMSE = 7,369.47`).
- **Leader Retrospektif pada Test Set (hanya untuk analisis pasca-eksperimen):** **Skenario 1 — Simple LSTM (Tanpa PCA)** (`Test RMSE = 7,146.05`).

---

## 4. Perbandingan Sebelum (`StandardScaler`) vs. Sesudah (`MinMaxScaler`)

| Horizon | Best Val Model (StandardScaler) | Best Test RMSE (StandardScaler) | Best Val Model (MinMaxScaler) | Best Test RMSE (MinMaxScaler) | Perubahan Terbaik |
|---|---|---:|---|---:|---:|
| Daily | S4 Stacked LSTM + PCA (`Val 1,096.25`) | `1,469.24` (S3) | **S1 Simple LSTM No-PCA (`Val 1,044.01`)** | **`1,273.17` (S1)** | **-196,07 RMSE** |
| Weekly | S2 Stacked LSTM No-PCA (`Val 4,406.11`) | `8,231.19` (S1) | **S3 Simple LSTM + PCA (`Val 3,253.41`)** | **`7,146.05` (S1)** | **-1.085,14 RMSE** |

Perubahan ke `MinMaxScaler` tidak hanya memenuhi persyaratan eksplisit modul UAS, tetapi juga menurunkan galat validasi maupun pengujian secara substansial pada kedua horizon.

---

## 5. Artefak yang Dihasilkan & Diverifikasi

- **12 Model Bundles (`models/`):** `model.keras` / `model.joblib`, `preprocessor.joblib` (`MinMaxScaler` + optional `PCA`), `target_scaler.joblib` (LSTM `MinMaxScaler`), `metadata.json`, `actual_vs_predicted.json`.
- **Laporan Metrik (`reports/metrics/`):** `experiment_results_daily.csv`, `experiment_results_weekly.csv`, `experiment_results_all.json`, `tuning_summary.json`.
- **Grafik Evaluasi (`reports/figures/`):** `09_scenario_comparison_daily.png` s.d. `12_actual_vs_predicted_weekly.png`.
