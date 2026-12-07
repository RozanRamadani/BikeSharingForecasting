# Bike Sharing Forecasting

> **Status Proyek:** **Final UAS Ready (`feat/uas-finalization`)** — Pipeline `MinMaxScaler` + `PCA` Terverifikasi, 12 Model Bundle Terlatih (6 Skenario × 2 Horizon), Aplikasi Streamlit UI/UX Terintegrasi, Laporan Akhir Word (`.docx`) Lengkap dengan 20 Visualisasi, dan **78/78 Pytest Passing**.

---

## 1. Ringkasan Proyek

**Bike Sharing Forecasting** adalah proyek **UAS Praktikum Machine Learning 2026/2027 (Bagian III: Prediksi/Regresi — LSTM)** menggunakan **Dataset C: UCI Bike Sharing Dataset (`data/raw/day.csv`, 731 hari)**.

- **Target Prediksi:** `cnt` (total penyewaan sepeda harian).
- **Dua Horizon Prediksi:**
  1. **Daily Prediction (`predict_daily`):** jumlah penyewaan **1 hari berikutnya** (`cnt[t + 1]`).
  2. **Weekly Prediction (`predict_weekly`):** **total kumulatif 7 hari berikutnya** (`sum(cnt[t+1 : t+8])`).
- **Pipeline Standar UAS (Bebas Data Leakage):**
  - Pembagian kronologis **80% Training (`467` Inner Train + `117` Validation) / 20% Testing (`147` hari)** tanpa pengacakan.
  - Penghapusan kolom leakage/identifier (`casual`, `registered`, `instant`).
  - Imputasi median Inner Train (termasuk anomali `hum = 0.0` pada `2011-03-10`) dan **`MinMaxScaler`** (di-fit hanya pada Inner Train).
  - Ekstraksi fitur **PCA (`95%` variance)** setelah `MinMaxScaler` pada Skenario 3, 4, dan 6 (`29` fitur → `11` komponen utama, `95,72%` varians kumulatif).
  - **96 hyperparameter tuning trials** strictly pada Validation split; pemilihan model terbaik via **Validation RMSE (`selection_split="val"`)**.

---

## 2. Enam Skenario Eksperimen & Model Terbaik

| Skenario | Model | PCA | Fitur | Daily Val RMSE | Daily Test RMSE | Weekly Val RMSE | Weekly Test RMSE |
|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **Simple LSTM** | Tidak | 29 | **1.044,01** | **1.273,17** | 3.419,68 | 7.146,05 |
| 2 | Stacked LSTM | Tidak | 29 | 1.076,94 | 1.491,35 | 3.265,14 | 10.216,27 |
| **3** | **Simple LSTM** | **Ya** | **11** | 1.060,38 | 1.351,20 | **3.253,41** | 7.369,47 |
| 4 | Stacked LSTM | Ya | 11 | 1.080,50 | 1.442,58 | 3.295,73 | 7.500,01 |
| 5 | Random Forest Regressor | Tidak | 29 | 1.421,77 | 1.645,90 | 7.694,24 | 11.394,70 |
| 6 | Random Forest Regressor | Ya | 11 | 1.146,72 | 1.632,19 | 5.082,24 | 10.370,77 |

- **Rekomendasi Model Terbaik (berdasarkan Validation RMSE):**
  - **Daily Prediction:** **Skenario 1 — Simple LSTM (Tanpa PCA)**
  - **Weekly Prediction:** **Skenario 3 — Simple LSTM (Dengan PCA)**

---

## 3. Struktur Proyek

```text
uas/
├── app.py                             # Aplikasi UI/UX Streamlit (4 halaman terintegrasi src.api)
├── .streamlit/config.toml             # Konfigurasi tema visual konsisten Streamlit
├── configs/
│   ├── default.yaml                   # Konfigurasi dataset, split 80/20, MinMaxScaler, PCA, skenario
│   └── experiments.yaml               # Ruang tuning 96 trials & EarlyStopping
├── data/raw/
│   ├── day.csv                        # Dataset resmi UCI Bike Sharing (731 baris, read-only)
│   └── Readme.txt                     # Dokumentasi resmi UCI
├── models/                            # 12 model bundle terlatih (Skenario 1–6 × Daily & Weekly)
├── reports/                           # Metrik CSV/JSON, tuning_summary.json, grafik EDA/evaluasi
├── src/
│   ├── api.py                         # Public Python backend facade (9 fungsi kontrak)
│   ├── inference.py                   # Engine inferensi Daily & Weekly + validasi input
│   ├── ui_service.py                  # Adapter UI Streamlit ↔ src.api (unit-testable)
│   ├── data/                          # acquire.py, loader.py, validator.py, feature_audit.py
│   ├── features/                      # engineering.py (24 fitur kausal → 29 terkodekan)
│   ├── preprocessing/                 # splitter.py, transformers.py (MinMaxScaler + PCA), pipeline.py
│   ├── models/                        # base.py, simple_lstm.py, stacked_lstm.py, random_forest.py
│   ├── evaluation/                    # metrics.py, reporting.py
│   └── pipelines/                     # experiment_runner.py
├── tests/                             # 7 modul Pytest (78 unit & integration tests + AppTest)
├── docs/
│   ├── BACKEND_CONTRACT.md            # Spesifikasi kontrak API src.api
│   └── report/
│       ├── assets/screenshots/        # 20 screenshot UI, grafik eksperimen, PCA, dan kode
│       └── final/
│           └── Laporan_UAS_Bike_Sharing_Forecasting.docx  # Dokumen laporan akhir Word
├── EXPERIMENT_LOG.md                  # Catatan eksperimen & tabel metrik aktual
├── CHANGELOG.md                       # Riwayat perubahan kode
├── HANDOVER.md                        # Panduan serah terima kelompok
├── requirements.txt                   # Dependensi Python 3.11–3.12 (CPU-only + Streamlit)
└── README.md                          # Dokumentasi utama proyek
```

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
   streamlit run app.py
   ```
   Tersedia 4 halaman utama: **Dashboard**, **Prediksi** (Daily & Weekly × 6 Skenario), **Evaluasi Model**, dan **Rekomendasi Model Terbaik**.
4. **Jalankan seluruh pengujian otomatis (`pytest`):**
   ```powershell
   python -m pytest -v
   ```
5. **(Opsional) Reproduksi eksperimen dari awal:**
   ```powershell
   python -m src.pipelines.experiment_runner --scenarios all --horizons daily weekly --force-retrain
   ```

---

## 5. Menggunakan Backend Python (`src.api`)

Detail spesifikasi 9 fungsi publik tersedia pada [`docs/BACKEND_CONTRACT.md`](docs/BACKEND_CONTRACT.md). Contoh cepat:

```python
from src.api import get_best_model, get_evaluation_results, load_best_model, load_dataset, predict_daily, predict_weekly

best_daily = get_best_model(horizon="daily")   # default selection_split="val" -> Skenario 1
best_weekly = get_best_model(horizon="weekly") # default selection_split="val" -> Skenario 3

bundle = load_best_model(horizon="daily")
recent_df = load_dataset(sort_chronologically=True).tail(28)
result = predict_daily(input_data=recent_df, model_bundle=bundle)
print("Prediksi Daily berikutnya:", result["predictions"][-1])
```

---

## 6. Dokumen Serah Terima & Laporan Akhir

- **Laporan Akhir Microsoft Word (`.docx`):** [`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`](docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx)
- **Panduan Serah Terima Kelompok:** [`HANDOVER.md`](HANDOVER.md)
- **Log Eksperimen & Metrik Aktual:** [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)
- **Riwayat Perubahan:** [`CHANGELOG.md`](CHANGELOG.md)
