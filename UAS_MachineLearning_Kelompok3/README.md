# Bike Sharing Forecasting

> **Status Proyek:** **Final UAS Ready (`feat/uas-finalization`)** — Struktur Kode Berbasis Materi Praktikum (`python/` + `main.py`), Pipeline `MinMaxScaler` + `PCA` Terverifikasi, 12 Model Bundle Terlatih (6 Skenario × 2 Horizon), Aplikasi Streamlit UI/UX Terintegrasi, Laporan Akhir Word (`.docx`) Lengkap dengan 20 Visualisasi, dan **78/78 Pytest Passing**.

---

## 1. Gambaran Umum Proyek

**Bike Sharing Forecasting** adalah proyek **UAS Praktikum Machine Learning 2026/2027 (Bagian III: Prediksi/Regresi — LSTM)** yang memprediksi jumlah penyewaan sepeda (`cnt`) menggunakan **Dataset C: UCI Bike Sharing Dataset (`data/raw/day.csv`, 731 hari, 2011–2012)**.

- **Target Prediksi:** `cnt` (total penyewaan sepeda harian).
- **Dua Horizon Prediksi:**
  1. **Daily Prediction (`predict_daily`):** jumlah penyewaan **1 hari berikutnya** (`cnt[t + 1]`).
  2. **Weekly Prediction (`predict_weekly`):** **total kumulatif 7 hari berikutnya** (`sum(cnt[t+1 : t+8])`).
- **Pipeline Standar Modul UAS (Bebas Data Leakage):**
  - Pembagian kronologis **80% Training (`467` Inner Train + `117` Validation) / 20% Testing (`147` hari)** tanpa pengacakan.
  - Penghapusan kolom leakage dan identifier (`casual`, `registered`, `instant`).
  - Pemeriksaan & penanganan missing value (termasuk anomali `hum = 0.0` pada `2011-03-10` diimputasi median Inner Train) serta **`MinMaxScaler`** (di-fit hanya pada Inner Train).
  - Ekstraksi fitur **PCA (`95%` variance)** setelah `MinMaxScaler` pada Skenario 3, 4, dan 6 (`29` fitur terkodekan → `11` komponen utama, `95,72%` varians kumulatif).
  - **96 hyperparameter tuning trials** secara eksklusif pada Validation split; pemilihan model terbaik melalui **Validation RMSE (`selection_split="val"`)**.

---

## 2. Enam Skenario Eksperimen & Model Terbaik

| Skenario | Model | PCA | Fitur | Daily Val RMSE | Daily Test RMSE | Weekly Val RMSE | Weekly Test RMSE |
|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **LSTM Sederhana** | Tidak | 29 | **1.044,01** | **1.273,17** | 3.419,68 | 7.146,05 |
| 2 | LSTM Bertingkat | Tidak | 29 | 1.076,94 | 1.491,35 | 3.265,14 | 10.216,27 |
| **3** | **LSTM Sederhana** | **Ya** | **11** | 1.060,38 | 1.351,20 | **3.253,41** | 7.369,47 |
| 4 | LSTM Bertingkat | Ya | 11 | 1.080,50 | 1.442,58 | 3.295,73 | 7.500,01 |
| 5 | Random Forest Regression | Tidak | 29 | 1.421,77 | 1.645,90 | 7.694,24 | 11.394,70 |
| 6 | Random Forest Regression | Ya | 11 | 1.146,72 | 1.632,19 | 5.082,24 | 10.370,77 |

- **Rekomendasi Model Terbaik (Unbiased Validation Selection — `selection_split="val"`):**
  - **Daily Prediction:** **Skenario 1 — LSTM Sederhana (Tanpa PCA)** (`Val RMSE = 1.044,01`, `Test RMSE = 1.273,17`, `Test MAE = 951,62`)
  - **Weekly Prediction:** **Skenario 3 — LSTM Sederhana (Dengan PCA)** (`Val RMSE = 3.253,41`, `Test RMSE = 7.369,47`, `Test MAE = 5.782,44`)

> **Catatan Status Akademik:** Pada `configs/default.yaml` dan `models/*/*/metadata.json`, kolom `academic_status` tetap mempertahankan `"Initial group proposal — pending lecturer/coordinator confirmation"` karena belum terdapat dokumen persetujuan administratif tertulis dari dosen/koordinator.

### Struktur Artefak Model Bundles (`models/`)

Seluruh 12 kombinasi (6 Skenario × 2 Horizon) disimpan sebagai **bundle mandiri** di `models/<family>/scenario_<id>_<horizon>/` dengan komposisi aktual:
- **`24` berkas `.joblib`:** `12` `preprocessor.joblib` (`MinMaxScaler` + `PCA` opsional, 1 per bundle), `8` `target_scaler.joblib` (`MinMaxScaler` khusus 8 bundle LSTM), dan `4` `model.joblib` (khusus 4 bundle Random Forest Regression).
- **`8` berkas `.keras`:** `model.keras` untuk 8 bundle LSTM Sederhana & LSTM Bertingkat.
- **`12` `metadata.json`** dan **`12` `actual_vs_predicted.json`**.

Seluruh pemuatan model (`python/pemodelan/manajemen_bundle.py`), inferensi (`python/aplikasi/inference.py`), dan aplikasi Streamlit (`main.py`) hanya membaca artefak mandiri di `models/`. Folder `data/processed/preprocessors/` bersifat opsional (hanya cache ekspor lokal jika `pipeline_preprocessing.py` dijalankan dengan `save_artifacts=True`), tidak dibutuhkan saat runtime, dan sengaja dikecualikan dari Git serta arsip distribusi ZIP.

---

## 3. Struktur Folder & Pemetaan Materi Praktikum

Seluruh kode sumber Python dikelompokkan di dalam folder `python/` mengikuti urutan materi praktikum Machine Learning agar mudah dibaca, dipelajari, dan dipresentasikan oleh mahasiswa:

```text
uas/
├── main.py                                    # Aplikasi utama Streamlit (4 halaman UI/UX)
├── .streamlit/config.toml                     # Tema visual konsisten Streamlit
├── configs/
│   ├── default.yaml                           # Konfigurasi dataset, split 80/20, MinMaxScaler, PCA, skenario
│   └── experiments.yaml                       # Ruang hyperparameter tuning (96 trials) & EarlyStopping
├── data/raw/
│   ├── day.csv                                # Dataset resmi UCI Bike Sharing (731 hari, read-only)
│   └── Readme.txt                             # Dokumentasi resmi UCI
├── python/
│   ├── preprocessing_data/                    # Pertemuan 2 — Data Preprocessing
│   │   ├── muat_dataset.py                    # Pemuatan & unduh dataset resmi UCI (day.csv)
│   │   ├── cek_missing_value.py               # Pemeriksaan missing value & deteksi anomali hum=0
│   │   ├── handling_missing_value.py          # Imputasi median/modus (train-only) & masking anomali
│   │   ├── validasi_data.py                   # Validasi skema, kronologis, & audit kolom leakage
│   │   ├── pembagian_data.py                  # Pembagian kronologis 80/20 (Inner Train/Val/Test)
│   │   └── pipeline_preprocessing.py          # Orkestrasi end-to-end preprocessing bebas leakage
│   ├── transformasi_data/                     # Pertemuan 3 — Data Transformation
│   │   └── minmax_scaler.py                   # FeaturePreprocessor (MinMaxScaler+OHE+PCA) & TargetScaler
│   ├── analisis_data/                         # EDA & Analisis Deskriptif
│   │   ├── visualisasi_eda.py                 # Grafik tren, musiman, korelasi, dan kualitas data
│   │   └── analisis_deskriptif.py             # Ringkasan statistik deskriptif dataset
│   ├── ekstraksi_fitur/                       # Pertemuan 5 — Ekstraksi Fitur
│   │   └── pca.py                             # Pembentukan PCA (95% varians: 29 -> 11 komponen)
│   ├── persiapan_time_series/                 # Persiapan Data Time Series Regresi
│   │   ├── feature_engineering.py             # 24 fitur kausal (siklis, lag 1/7/14, rolling mean 7/14)
│   │   └── sequence_generator.py              # Sliding window 3D LSTM (14 hari), tabular 2D RF, target Daily/Weekly
│   ├── pemodelan/                             # Pertemuan 11 — Deep Learning & Regresi ML
│   │   ├── manajemen_bundle.py                # Simpan & muat model bundle (.keras/.joblib + scaler + metadata)
│   │   ├── lstm_sederhana.py                  # Simple LSTM (1 lapis LSTM + Dropout + Dense)
│   │   ├── lstm_bertingkat.py                 # Stacked LSTM (2-3 lapis LSTM bertumpuk)
│   │   └── random_forest_regression.py        # Random Forest Regression (pembanding ML)
│   ├── evaluasi/                              # Pertemuan 10 — Evaluasi Model
│   │   ├── metrik_regresi.py                  # MSE, RMSE, MAE, MAPE, sMAPE
│   │   ├── visualisasi_hasil.py               # Ekspor CSV/JSON & grafik perbandingan 6 skenario
│   │   └── evaluasi_skenario.py               # Runner 6 skenario, tuning 96 trials, seleksi terbaik
│   ├── prediksi/                              # Prediksi Horizon Daily & Weekly
│   │   ├── prediksi_harian.py                 # Wrapper prediksi harian (cnt[t+1])
│   │   └── prediksi_mingguan.py               # Wrapper prediksi mingguan (total 7 hari)
│   ├── aplikasi/                              # Lapisan Integrasi Aplikasi & UI
│   │   ├── inference.py                       # Engine inferensi & validasi input bebas leakage
│   │   ├── api.py                             # Facade publik backend (9 fungsi kontrak)
│   │   └── ui_service.py                      # Adapter antara main.py (Streamlit) dan api.py
│   └── pendukung/                             # Utilitas Konfigurasi & Reproducibility
│       ├── konfigurasi.py                     # Loader & validasi configs/default.yaml
│       └── reproducibility.py                 # Penguncian random seed=42 (Python/NumPy/TF)
├── models/                                    # 12 model bundle terlatih (Skenario 1–6 × Daily & Weekly)
├── reports/                                   # Metrik CSV/JSON, tuning_summary.json, dan grafik evaluasi
├── tests/                                     # 7 modul Pytest (78 unit & integration tests + AppTest)
├── docs/
│   ├── BACKEND_CONTRACT.md                    # Spesifikasi kontrak API python.aplikasi.api
│   └── report/
│       ├── assets/screenshots/                # 20 screenshot UI, visualisasi eksperimen, PCA, dan kode
│       └── final/
│           └── Laporan_UAS_Bike_Sharing_Forecasting.docx  # Dokumen laporan akhir Word
├── EXPERIMENT_LOG.md                          # Catatan eksperimen & tabel metrik aktual
├── CHANGELOG.md                               # Riwayat perubahan proyek
├── HANDOVER.md                                # Panduan serah terima kelompok
├── requirements.txt                           # Dependensi Python 3.11–3.12 (CPU-only + Streamlit)
└── README.md                                  # Dokumentasi utama proyek
```

### Tabel Pemetaan Modul ke Materi Praktikum

| Urutan Alur | Materi Praktikum | Folder di `python/` | Peran Utama |
|---:|---|---|---|
| 1 | Pertemuan 2 — Data Preprocessing | `python/preprocessing_data/` | Memuat `day.csv`, cek & tangani missing value (`hum=0`), validasi anti-leakage, split kronologis 80/20 |
| 2 | Pertemuan 3 — Data Transformation | `python/transformasi_data/` | OneHotEncoder & normalisasi `MinMaxScaler` (fitur + target LSTM, train-only) |
| 3 | EDA & Analisis Data | `python/analisis_data/` | Statistik deskriptif & grafik eksplorasi tren/musiman |
| 4 | Pertemuan 5 — Ekstraksi Fitur | `python/ekstraksi_fitur/` | Ekstraksi fitur **PCA** 95% varians (`29 → 11` komponen utama) |
| 5 | Persiapan Time Series | `python/persiapan_time_series/` | Fitur lag/rolling/siklis kausal & sliding window 14 hari (3D LSTM / 2D RF) |
| 6 | Pertemuan 11 — Deep Learning & ML | `python/pemodelan/` | Arsitektur LSTM Sederhana, LSTM Bertingkat, Random Forest Regression, & penyimpanan bundle |
| 7 | Pertemuan 10 — Evaluasi | `python/evaluasi/` | Metrik MSE/RMSE/MAE/MAPE/sMAPE, tuning 96 trials, visualisasi & ranking 6 skenario |
| 8 | Prediksi & Aplikasi | `python/prediksi/`, `python/aplikasi/`, `main.py` | Inferensi Daily/Weekly, kontrak API publik, dan antarmuka web Streamlit |

---

## 4. Instalasi & Cara Menjalankan (Windows PowerShell, CPU-Only)

1. **Siapkan virtual environment (Python 3.11 atau 3.12, 64-bit):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Pasang seluruh dependensi:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Jalankan aplikasi web Streamlit:**
   ```powershell
   streamlit run main.py
   ```
   Tersedia 4 halaman utama: **Dashboard**, **Prediksi** (Daily & Weekly × 6 Skenario), **Evaluasi Model**, dan **Rekomendasi Model Terbaik**.
4. **Jalankan seluruh pengujian otomatis (`pytest`):**
   ```powershell
   python -m pytest -v
   ```
5. **(Opsional) Reproduksi eksperimen dari awal (tidak perlu dijalankan jika hanya memakai model terlatih):**
   ```powershell
   python -m python.evaluasi.evaluasi_skenario --scenarios all --horizons daily weekly --force-retrain
   ```

---

## 5. Cara Menggunakan Backend Python (`python.aplikasi.api`)

Detail spesifikasi 9 fungsi kontrak publik tersedia pada [`docs/BACKEND_CONTRACT.md`](docs/BACKEND_CONTRACT.md). Contoh cepat:

```python
from python.aplikasi.api import (
    get_best_model,
    get_evaluation_results,
    load_best_model,
    load_dataset,
    predict_daily,
    predict_weekly,
)

best_daily = get_best_model(horizon="daily")   # default selection_split="val" -> Skenario 1
best_weekly = get_best_model(horizon="weekly") # default selection_split="val" -> Skenario 3

bundle = load_best_model(horizon="daily")
recent_df = load_dataset(sort_chronologically=True).tail(28)
result = predict_daily(input_data=recent_df, model_bundle=bundle)
print("Prediksi Daily berikutnya:", result["predictions"][-1])
```

---

## 6. Laporan Akhir & Dokumen Serah Terima

- **Laporan Akhir Microsoft Word (`.docx`):** [`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`](docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx)
- **Kontrak Backend Python:** [`docs/BACKEND_CONTRACT.md`](docs/BACKEND_CONTRACT.md)
- **Panduan Serah Terima Kelompok:** [`HANDOVER.md`](HANDOVER.md)
- **Log Eksperimen & Metrik Aktual:** [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)
- **Riwayat Perubahan:** [`CHANGELOG.md`](CHANGELOG.md)
