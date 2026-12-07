# HANDOVER.md — Panduan Serah Terima Proyek UAS

Dokumen ini merupakan panduan resmi serah terima proyek **Bike Sharing Forecasting — UAS Praktikum Machine Learning 2026/2027** bagi seluruh anggota kelompok.

---

## 1. Ringkasan Pekerjaan yang Sudah Selesai

1. **Perbaikan & Retraining Machine Learning (`MinMaxScaler` + `PCA`):**
   - Seluruh pipeline menggunakan **`MinMaxScaler`** (di-fit eksklusif pada Inner Train) sesuai ketentuan modul UAS, baik pada fitur (`FeaturePreprocessor`) maupun target LSTM (`TargetScaler`).
   - Ekstraksi fitur **PCA (`95%` variance)** mereduksi `29` fitur terkodekan menjadi **`11` komponen utama** (`95,72%` varians kumulatif).
   - Seluruh **96 tuning trials** dan **12 model bundles** (`models/`) telah dilatih dan dievaluasi secara reproduksibel (`random_seed=42`).
   - Bebas *data leakage*: kolom `casual`, `registered`, `instant` selalu dihapus dan pembagian data mempertahankan chronological split 80/20.
2. **Struktur Kode Berbasis Materi Praktikum (`python/` + `main.py`):**
   - Seluruh modul Python tersusun rapi di dalam folder `python/` mengikuti alur materi praktikum: `preprocessing_data/`, `transformasi_data/`, `analisis_data/`, `ekstraksi_fitur/`, `persiapan_time_series/`, `pemodelan/`, `evaluasi/`, `prediksi/`, `aplikasi/`, dan `pendukung/`.
   - Titik masuk utama aplikasi Streamlit berada pada **`main.py`** (`streamlit run main.py`).
   - Seluruh 12 model bundle mandiri di `models/` memuat total **`24` berkas `.joblib`** (`12 preprocessor.joblib`, `8 target_scaler.joblib`, `4 model.joblib`) serta `8 model.keras`, `12 metadata.json`, dan `12 actual_vs_predicted.json`. Seluruh artefak terverifikasi identik secara numerik (`max_abs_diff <= 1.5e-11`) tanpa melatih ulang model. Folder `data/processed/preprocessors/` hanya cache ekspor opsional lokal dan tidak dibutuhkan saat runtime maupun di dalam ZIP distribusi.
3. **Aplikasi Streamlit UI/UX (`main.py` + `.streamlit/config.toml` + `python/aplikasi/ui_service.py`):**
   - Terintegrasi langsung dengan facade backend `python.aplikasi.api` tanpa duplikasi preprocessing dan tanpa retraining dari UI.
   - Terdiri dari 4 halaman utama: **Dashboard**, **Prediksi** (Daily & Weekly × 6 skenario, 3 mode input, konversi satuan nyata °C/%/km/jam, interpretasi otomatis), **Evaluasi Model** (tabel lengkap + grafik perbandingan + grafik Aktual vs Prediksi + PCA scree plot), dan **Rekomendasi Model Terbaik** (terpisah Daily & Weekly berdasarkan Validation RMSE).
4. **20 Screenshot & Visualisasi Otomatis (`docs/report/assets/screenshots/`):**
   - `01`–`05`: Tangkapan layar penuh live Chrome dari aplikasi Streamlit.
   - `06`–`14`: Visualisasi aktual missing value, MinMaxScaler, PCA explained variance, perbandingan RMSE/MAE/MAPE/sMAPE, Aktual vs Prediksi Daily/Weekly, Training Time, dan Testing Time.
   - `15`–`20`: Tangkapan kode program representatif dari modul-modul utama proyek.
5. **Laporan Akhir Microsoft Word (`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`):**
   - Disusun mengikuti format laporan praktikum pada `contoh laporan.docx` (`A4`, margin `T=2.5cm, B=2.5cm, L=3.0cm, R=2.5cm`, `Times New Roman`, `Heading 1` `1.`–`7.` & `Heading 2` bertingkat tanpa format `BAB I`–`BAB V`, tabel `9pt`, caption gambar `9pt italic`, daftar pustaka IEEE `10pt`).
   - Memuat Halaman Sampul (dengan placeholder jelas), bagian `1. Pendahuluan` hingga `7. Daftar Pustaka` (terpisah Referensi Ilmiah/Teknis dan Referensi Desain UI/UX), serta seluruh 20 screenshot yang terintegrasi langsung pada subbagiannya masing-masing.
6. **Pembersihan Repositori, Pengujian Otomatis, dan Paket Distribusi ZIP:**
   - Seluruh **78 unit & integration tests** (termasuk `Streamlit AppTest` pada `main.py`) lulus 100%.
   - Arsip siap distribusi tersedia pada **`Bike_Sharing_Forecasting_UAS_Final.zip`** (bebas cache, `.git`, dan file sementara).

---

## 2. Lokasi Aset Utama Proyek

| Aset | Lokasi |
|---|---|
| **Aplikasi Utama Streamlit** | `main.py`, `.streamlit/config.toml`, `python/aplikasi/ui_service.py` |
| **Source Code Berbasis Praktikum** | `python/` (10 subpackage terstruktur) |
| **Backend Public API** | `python/aplikasi/api.py`, `docs/BACKEND_CONTRACT.md` |
| **Dataset Utama (Read-Only)** | `data/raw/day.csv` |
| **12 Model Bundles Terlatih** | `models/simple_lstm/`, `models/stacked_lstm/`, `models/random_forest/` |
| **Metrik Aktual (CSV/JSON)** | `reports/metrics/experiment_results_daily.csv`, `experiment_results_weekly.csv`, `experiment_results_all.json`, `tuning_summary.json` |
| **Laporan Akhir Word (`.docx`)** | `docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx` |
| **Seluruh 20 Screenshot Laporan** | `docs/report/assets/screenshots/` |
| **Paket Distribusi Siap Kirim** | `Bike_Sharing_Forecasting_UAS_Final.zip` |
| **Catatan Eksperimen & Perubahan** | `EXPERIMENT_LOG.md`, `CHANGELOG.md` |

---

## 3. Cara Instalasi & Menjalankan Aplikasi

```powershell
# 1. Buat & aktifkan virtual environment (Python 3.11 atau 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Pasang dependensi CPU-only + Streamlit
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Jalankan aplikasi Streamlit
streamlit run main.py

# 4. Jalankan seluruh unit & integration tests
python -m pytest -v
```

> **Catatan:** Jangan menjalankan `--force-retrain` kecuali ada perubahan konfigurasi/data yang disengaja, karena seluruh 12 model bundle terlatih sudah siap pakai di `models/`.

---

## 4. Ringkasan Hasil Enam Skenario & Model Terbaik (`MinMaxScaler`)

| Skenario | Model | PCA | Daily Val RMSE | Daily Test RMSE | Weekly Val RMSE | Weekly Test RMSE |
|---:|---|---|---:|---:|---:|---:|
| **1** | **LSTM Sederhana** | Tidak | **1.044,01** | **1.273,17** | 3.419,68 | 7.146,05 |
| 2 | LSTM Bertingkat | Tidak | 1.076,94 | 1.491,35 | 3.265,14 | 10.216,27 |
| **3** | **LSTM Sederhana** | **Ya** | 1.060,38 | 1.351,20 | **3.253,41** | 7.369,47 |
| 4 | LSTM Bertingkat | Ya | 1.080,50 | 1.442,58 | 3.295,73 | 7.500,01 |
| 5 | Random Forest Regression | Tidak | 1.421,77 | 1.645,90 | 7.694,24 | 11.394,70 |
| 6 | Random Forest Regression | Ya | 1.146,72 | 1.632,19 | 5.082,24 | 10.370,77 |

- **Model Terbaik Daily (Validation RMSE):** **Skenario 1 — LSTM Sederhana (Tanpa PCA)** (`Val RMSE = 1.044,01`, `Test RMSE = 1.273,17`, `Test MAE = 951,62`)
- **Model Terbaik Weekly (Validation RMSE):** **Skenario 3 — LSTM Sederhana (Dengan PCA)** (`Val RMSE = 3.253,41`, `Test RMSE = 7.369,47`, `Test MAE = 5.782,44`)
- **Status Testing Terakhir:** **78 passed, 0 failed** (`python -m pytest -v`).

---

## 5. Bagian yang Masih Menjadi Tanggung Jawab Kelompok (Non-Teknis)

Buka [`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`](docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx) di Microsoft Word lalu lengkapi placeholder **`[PERLU DILENGKAPI KELOMPOK]`** pada Halaman Sampul:

1. **Logo Institusi / Universitas** (ganti kotak placeholder `[LOGO INSTITUSI]`).
2. **Nama Dosen Pengampu**.
3. **Nama Kelompok & Kelas**.
4. **Nama Lengkap dan NIM seluruh anggota kelompok** pada tabel cover.
5. **Nama Program Studi / Fakultas dan Universitas**.
6. *(Opsional)* Tambahkan Daftar Isi / Daftar Gambar / Daftar Tabel otomatis di Word jika disyaratkan dosen, lalu ekspor ke PDF apabila pengumpulan meminta format PDF.
7. **Slide Presentasi UAS** dan **Push/PR GitHub** untuk branch `feat/uas-finalization` (apabila akun sudah memiliki akses tulis ke repo tujuan atau melalui fork pribadi).
