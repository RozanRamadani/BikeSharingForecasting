# HANDOVER.md — Panduan Serah Terima Proyek UAS

Dokumen ini disusun untuk anggota kelompok yang akan melanjutkan penyempurnaan laporan akhir, presentasi, dan demonstrasi proyek **Bike Sharing Forecasting — UAS Praktikum Machine Learning 2026/2027**.

---

## 1. Status Akhir Proyek (Siap Pakai & Terverifikasi)

Seluruh komponen teknis berikut sudah selesai, dijalankan secara aktual, dan lulus seluruh pengujian otomatis (`pytest`):

1. **Machine Learning Pipeline (`MinMaxScaler` + `PCA` + 6 Skenario × 2 Horizon):**
   - Seluruh `StandardScaler` telah diganti ke **`MinMaxScaler`** sesuai modul UAS (pada `FeaturePreprocessor`, `TargetScaler`, config, training, evaluasi, bundle model, dan inference).
   - PCA (`95%` variance) mereduksi `29` fitur terkodekan menjadi **`11` komponen utama** (`95,72%` cumulative explained variance), di-fit hanya pada Inner Train.
   - Seluruh **96 tuning trials** dan **12 model bundles** (`models/`) telah dilatih ulang dan dievaluasi secara reproduksibel (`random_seed=42`).
   - Bebas *data leakage*: `casual`, `registered`, `instant` selalu dibuang; chronological 80/20 split dipertahankan.
2. **Backend API (`src.api`):**
   - Seluruh 9 fungsi kontrak tetap kompatibel (`load_dataset`, `validate_dataset`, `preprocess_data`, `run_experiments`, `get_evaluation_results`, `get_best_model`, `load_best_model`, `predict_daily`, `predict_weekly`).
   - Pemilihan model terbaik default menggunakan **`selection_split="val"`** (*unbiased validation selection*):
     - **Daily Terbaik:** Skenario 1 — Simple LSTM (Tanpa PCA) (`Val RMSE = 1.044,01`, `Test RMSE = 1.273,17`)
     - **Weekly Terbaik:** Skenario 3 — Simple LSTM (Dengan PCA) (`Val RMSE = 3.253,41`, `Test RMSE = 7.369,47`)
3. **Aplikasi UI/UX Streamlit (`app.py`):**
   - Terintegrasi langsung dengan `src.api` melalui `src/ui_service.py`.
   - Memiliki 4 halaman utama: **Dashboard**, **Prediksi** (Daily/Weekly × 6 Skenario, 3 mode input), **Evaluasi Model**, dan **Rekomendasi Model Terbaik**.
4. **Kerangka Laporan Akademik (`docs/report/`):**
   - Tersedia `BAB_1` hingga `BAB_5` + `docs/report/README.md`, seluruh tabel metrik sudah terisi angka aktual dari keluaran program.

---

## 2. Cara Menjalankan Proyek di Komputer Lokal

```powershell
# 1. Aktifkan virtual environment (disarankan Python 3.11 atau 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Pasang dependensi CPU-only + Streamlit
pip install -r requirements.txt

# 3. Jalankan seluruh unit & integration test (termasuk Streamlit AppTest)
python -m pytest -v

# 4. Jalankan aplikasi web Streamlit
streamlit run app.py
```

> **Catatan Penting:** Jangan menjalankan ulang training (`experiment_runner --force-retrain`) kecuali ada perubahan dataset/konfigurasi yang disengaja, karena seluruh 12 bundle model terlatih sudah tersimpan di folder `models/` dan siap langsung digunakan oleh `app.py` maupun `src.api`.

---

## 3. Tugas yang Masih Perlu Diselesaikan Anggota Kelompok (Non-Kode / Akademik)

1. **Pengambilan Screenshot UI/UX Streamlit:**
   - Jalankan `streamlit run app.py` dan ambil tangkapan layar untuk 4 slot yang sudah ditandai `[SLOT SCREENSHOT UI/UX]` di [`docs/report/BAB_4_HASIL_DAN_PEMBAHASAN.md`](docs/report/BAB_4_HASIL_DAN_PEMBAHASAN.md):
     - Halaman Dashboard
     - Halaman Prediksi (contoh Daily Prediction dan Weekly Prediction)
     - Halaman Evaluasi Model & grafik perbandingan
     - Halaman Rekomendasi Model Terbaik
2. **Penyusunan Dokumen Laporan Akhir (Word / PDF / LaTeX):**
   - Gabungkan `docs/report/BAB_1_PENDAHULUAN.md` s.d. `BAB_5_KESIMPULAN_DAN_SARAN.md` ke format template kampus.
   - Lengkapi halaman sampul, nama & NIM anggota kelompok, kata pengantar, daftar gambar/tabel, serta masukkan grafik dari `reports/figures/01_*.png` hingga `12_*.png`.
3. **Pembuatan Slide Presentasi UAS:**
   - Gunakan tabel dan ringkasan di `EXPERIMENT_LOG.md` dan `docs/report/BAB_4_HASIL_DAN_PEMBAHASAN.md` sebagai bahan slide agar seluruh angka 100% konsisten dengan aplikasi yang didemokan.
4. **Konfirmasi Administratif Dosen/Asisten:**
   - Pastikan tabel 6 skenario dan pilihan PCA telah sesuai arahan akhir dosen/asisten praktikum.

---

## 4. Peta File Penting

| Kebutuhan | Lokasi File |
|---|---|
| Aplikasi UI Streamlit | `app.py`, `src/ui_service.py` |
| Backend Public API | `src/api.py`, `docs/BACKEND_CONTRACT.md` |
| Konfigurasi Eksperimen | `configs/default.yaml`, `configs/experiments.yaml` |
| Tabel Hasil Aktual (CSV/JSON) | `reports/metrics/experiment_results_daily.csv`, `experiment_results_weekly.csv`, `experiment_results_all.json`, `tuning_summary.json` |
| Grafik EDA & Evaluasi | `reports/figures/01_*.png` s.d. `12_*.png` |
| Model Terlatih (12 Bundles) | `models/simple_lstm/`, `models/stacked_lstm/`, `models/random_forest/` |
| Kerangka Laporan BAB I–V | `docs/report/` |
| Catatan Eksperimen & Perubahan | `EXPERIMENT_LOG.md`, `CHANGELOG.md` |
