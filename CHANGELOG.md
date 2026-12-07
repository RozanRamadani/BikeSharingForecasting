# CHANGELOG.md — Bike Sharing Forecasting

Seluruh perubahan kode, eksperimen ML, UI/UX Streamlit, pengujian, dan dokumentasi selama finalisasi UAS (`feat/uas-finalization`).

---

## [Penyelarasan Format Laporan Praktikum & Finalisasi Dokumentasi] — 2026-12-07 (`feat/uas-finalization`)

### Perbaikan Struktur Laporan Akhir Word (`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`)
- Mengubah total struktur laporan dari format skripsi (`BAB I`–`BAB V` + `LAMPIRAN` terpisah) menjadi format laporan praktikum sesuai `contoh laporan.docx` menggunakan `Heading 1` dan `Heading 2` bernomor bertingkat: `1. Pendahuluan`, `2. Metode Machine Learning dan Deep Learning`, `3. Dataset yang Digunakan`, `4. Tahapan Implementasi`, `5. Hasil dan Pembahasan`, `6. Kesimpulan`, dan `7. Daftar Pustaka` (terpisah Referensi Ilmiah/Teknis dan Desain UI/UX).
- Mengintegrasikan seluruh **20 screenshot** (`01_*.png` s.d. `20_*.png`) langsung ke subbagian praktikum yang relevan (`Gambar 3.1`, `Gambar 4.1`–`4.8`, `Gambar 5.1`–`5.11`) disertai penjelasan tujuan, proses, output, dan analisis tanpa duplikasi.
- Memverifikasi seluruh angka tabel (`Tabel 3.1`–`5.7`) langsung dari artefak aktual `reports/metrics/*` dan `models/*/*/metadata.json` (`731` baris, split `467/117/147`, `29 -> 11` PCA `95,72%`, `96` tuning trials, Daily S1 Val RMSE `1.044,01`, Weekly S3 Val RMSE `3.253,41`).

### Klarifikasi Artefak & Pembaruan Dokumentasi
- Memperbarui `README.md` dan `HANDOVER.md` untuk mendokumentasikan secara transparan komposisi aktual `models/` (`12` bundle mandiri: `12 preprocessor.joblib`, `8 target_scaler.joblib`, `4 model.joblib`, `8 model.keras`) serta menegaskan bahwa `data/processed/preprocessors/` hanya cache opsional lokal yang tidak dipakai saat runtime.
- Mempertahankan status akademik `"Initial group proposal — pending lecturer/coordinator confirmation"` pada `configs/default.yaml` dan metadata model karena belum ada bukti konfirmasi tertulis dari dosen/koordinator.

---

## [Refactoring Struktur Kode Berbasis Materi Praktikum] — 2026-12-07 (`feat/uas-finalization`)

### Restrukturisasi Folder & Penamaan Modul
- Mengganti folder `src/` menjadi `python/` yang dikelompokkan mengikuti urutan materi praktikum Machine Learning:
  - `python/preprocessing_data/` (Pertemuan 2: `muat_dataset.py`, `cek_missing_value.py`, `handling_missing_value.py`, `validasi_data.py`, `pembagian_data.py`, `pipeline_preprocessing.py`)
  - `python/transformasi_data/` (Pertemuan 3: `minmax_scaler.py`)
  - `python/analisis_data/` (EDA: `visualisasi_eda.py`, `analisis_deskriptif.py`)
  - `python/ekstraksi_fitur/` (Pertemuan 5: `pca.py`)
  - `python/persiapan_time_series/` (`feature_engineering.py`, `sequence_generator.py`)
  - `python/pemodelan/` (Pertemuan 11: `manajemen_bundle.py`, `lstm_sederhana.py`, `lstm_bertingkat.py`, `random_forest_regression.py`)
  - `python/evaluasi/` (Pertemuan 10: `metrik_regresi.py`, `visualisasi_hasil.py`, `evaluasi_skenario.py`)
  - `python/prediksi/` (`prediksi_harian.py`, `prediksi_mingguan.py`)
  - `python/aplikasi/` (`inference.py`, `api.py`, `ui_service.py`)
  - `python/pendukung/` (`konfigurasi.py`, `reproducibility.py`)
- Mengganti titik masuk utama Streamlit `app.py` menjadi **`main.py`** (`streamlit run main.py`) dan menyelaraskan label tampilan model (`LSTM Sederhana`, `LSTM Bertingkat`, `Random Forest Regression`).

### Preservasi Hasil Eksperimen & Migrasi Artefak Tanpa Retraining
- Memigrasikan seluruh 24 berkas `.joblib` (`models/*/*/preprocessor.joblib`, `models/*/*/target_scaler.joblib`, `data/processed/preprocessors/*.joblib`) ke jalur kelas `python.transformasi_data.minmax_scaler` tanpa melatih ulang model.
- Memverifikasi paritas numerik identik (`max_abs_diff <= 1.5e-11`) terhadap seluruh 12 berkas `actual_vs_predicted.json` setelah `src/` dihapus.
- Memperbarui seluruh 7 modul uji di `tests/`, dokumentasi (`README.md`, `HANDOVER.md`, `docs/BACKEND_CONTRACT.md`), referensi path pada laporan Word final, serta memaketkan distribusi bersih `Bike_Sharing_Forecasting_UAS_Final.zip`.

---

## [Finalisasi Laporan Word, UI/UX & Pembersihan Repositori] — 2026-12-07 (`feat/uas-finalization`)

### Penyempurnaan UI/UX Streamlit (Berbasis Riset Referensi Resmi)
- Menambahkan `.streamlit/config.toml` dengan palet warna akademik konsisten (`#1E40AF`, `#F4F6FA`, `#0F172A`).
- Memperbarui `app.py` dan `src/ui_service.py`:
  - Kartu KPI berbingkai (`border=True`) dengan hierarki F-pattern, tooltip, dan micro-context.
  - Grafik tren historis Dashboard dengan arsiran split kronologis 80/20 (Inner Train / Validation / Test) dan MA-14.
  - Konversi satuan nyata (`°C`, `%`, `km/jam`) pada slider input Prediksi, dukungan URL query parameters (`st.query_params`), kartu interpretasi otomatis, dan grafik konteks historis vs titik/rentang prediksi.
  - Penambahan grafik **Aktual vs. Prediksi** langsung di halaman Evaluasi Model, pelabelan nilai langsung pada grafik batang, serta scree plot + kurva kumulatif PCA.
  - Kartu rekomendasi berdampingan dengan narasi alasan pemilihan berbasis Validation RMSE.

### Otomatisasi Screenshot & Laporan Akhir Microsoft Word (`.docx`)
- Membuat 20 gambar beresolusi tinggi di `docs/report/assets/screenshots/`:
  - 5 tangkapan layar penuh live Chrome dari aplikasi Streamlit (`01_dashboard.png` s.d. `05_best_model.png`).
  - 9 visualisasi aktual preprocessing, MinMaxScaler, PCA explained variance, perbandingan metrik, Aktual vs Prediksi, serta waktu komputasi (`06` s.d. `14`).
  - 6 tangkapan potongan kode representatif (`15` s.d. `20`).
- Menyusun dokumen laporan akhir **`docs/report/final/Laporan_UAS_Bike_Sharing_Forecasting.docx`** sesuai format `contoh laporan.docx` (A4, Times New Roman, Cover, BAB I–V, Daftar Pustaka terpisah Ilmiah & Desain UI/UX, Lampiran kode & hasil pytest) dan memverifikasi integritasnya secara programatis.

### Pembersihan Dokumentasi Markdown Redundan
- Menghapus 10 file Markdown laporan/milestone yang isinya telah digabung ke dokumen Word final (`docs/report/BAB_1..5.md`, `docs/report/README.md`, `docs/MILESTONE_4_AUDIT.md`, `docs/DATASET.md`, `docs/PREPROCESSING.md`, `docs/MODELING.md`).
- Menyederhanakan dan menyinkronkan `README.md` dan `HANDOVER.md` agar tidak ada tautan rusak.

---

## [Finalisasi UAS] — 2026-12-07 (`feat/uas-finalization`)

### Perbaikan Machine Learning & Preprocessing (Kepatuhan Modul UAS)
- **Migrasi `StandardScaler` → `MinMaxScaler` secara menyeluruh & konsisten:**
  - `configs/default.yaml`: mengganti `preprocessing.scaler` dan `preprocessing_placeholder.scaler` ke `"MinMaxScaler"`.
  - `configs/experiments.yaml`: mengganti `target_scaling.lstm` ke `"MinMaxScaler"`.
  - `src/preprocessing/transformers.py`: mengganti scaler pada `FeaturePreprocessor` menjadi `MinMaxScaler(feature_range=(0.0, 1.0))` (di-fit eksklusif pada Inner Train sebelum PCA) dan memperbarui metadata (`numeric_scaler_data_min`, `numeric_scaler_data_max`, `numeric_scaler_scale`, `numeric_scaler_min`).
  - `src/preprocessing/pipeline.py`: meneruskan `scaler_type=cfg.preprocessing.scaler` ke `FeaturePreprocessor`.
  - `src/models/base.py`: mengganti `TargetScaler` menjadi `MinMaxScaler(feature_range=(0.0, 1.0), clip=False)` agar konsisten dengan modul UAS sekaligus mendukung ekstrapolasi tren tanpa clipping.
  - `src/pipelines/experiment_runner.py`: mencatat metadata `target_scaling` berbasis `MinMaxScaler` dan mengekspor `retrospective_best_by_horizon` di `get_evaluation_results()`.
- **Perbaikan Reporting Pemilihan Model (`src/evaluation/reporting.py`):**
  - Memperbaiki `best_by_horizon` pada `experiment_results_all.json` agar diurutkan berdasarkan **`val_rmse`** (*unbiased validation selection*), memisahkan pemenang retrospektif pada `retrospective_best_by_horizon`, menambahkan `val_mape` & `val_smape` ke CSV ekspor, dan menyelaraskan plot Aktual vs Prediksi dengan model pilihan validasi.
- **Retuning & Retraining Penuh (96 Trials + 12 Model Bundles):**
  - Menjalankan ulang `python -m src.preprocessing.pipeline` (`29` → `11` PCs, `95.72%` cumulative variance).
  - Menjalankan ulang `python -m src.pipelines.experiment_runner --scenarios all --horizons daily weekly --force-retrain` sehingga seluruh 12 bundle `models/`, metrik `reports/metrics/`, dan grafik `reports/figures/09–12` diperbarui dari hasil aktual `MinMaxScaler` dan kompatibel dengan scikit-learn modern.

### Penguatan Backend & Inference
- `src/inference.py`: menambahkan validasi konversi numerik dan non-finite pada seluruh kolom prediktor wajib di `_validate_inference_dataframe()` serta memperbarui docstring `predict_daily()` / `predict_weekly()`.

### Implementasi UI/UX Streamlit
- `src/ui_service.py`: lapisan adapter yang dapat diuji (*unit-testable*) menghubungkan Streamlit ke `src.api` (ringkasan dataset, tabel evaluasi 6 skenario, rekomendasi model terbaik berbasis validation, jendela simulasi bebas leakage, dan parsing CSV unggahan).
- `app.py`: aplikasi web Streamlit multi-halaman (**Dashboard**, **Prediksi**, **Evaluasi Model**, **Rekomendasi Model Terbaik**) terintegrasi penuh dengan `src.api` dan `@st.cache_resource` / `@st.cache_data`.
- `requirements.txt`: menambahkan `streamlit` dan menyesuaikan constraint kompatibilitas Python 3.11–3.12 (CPU-only).

### Pengujian & Quality Assurance
- Memperbarui `tests/test_environment.py`, `tests/test_preprocessing.py`, `tests/test_models_and_experiments.py`, `tests/test_milestone4_audit.py`, dan `tests/test_inference_and_api.py` untuk memverifikasi `MinMaxScaler`, 11 komponen PCA, validasi tipe input, dan pemilihan model berbasis validasi (Skenario 1 Daily, Skenario 3 Weekly).
- Menambahkan `tests/test_ui_integration.py` (uji adapter UI untuk semua 6 skenario × 2 horizon, validasi error input, anti-leakage simulasi, dan `Streamlit AppTest` untuk seluruh halaman `app.py`).

### Dokumentasi & Kerangka Laporan Akademik UAS
- Membuat kerangka laporan akademik lengkap di `docs/report/`: `README.md`, `BAB_1_PENDAHULUAN.md`, `BAB_2_LANDASAN_TEORI.md`, `BAB_3_METODOLOGI.md`, `BAB_4_HASIL_DAN_PEMBAHASAN.md`, `BAB_5_KESIMPULAN_DAN_SARAN.md`.
- Membuat `EXPERIMENT_LOG.md`, `CHANGELOG.md`, dan `HANDOVER.md`.
- Memperbarui `README.md`, `docs/PREPROCESSING.md`, `docs/MODELING.md`, dan `docs/BACKEND_CONTRACT.md` agar 100% sinkron dengan hasil `MinMaxScaler` dan aplikasi Streamlit.

---

## [Milestones 1–5] — Commit Awal (`582bc79`)
- Implementasi awal backend dan ML core oleh anggota sebelumnya (`day.csv`, EDA, pipeline `StandardScaler` + PCA, 6 skenario model, 96 tuning trials, facade `src.api`, dan 59 unit tests).
