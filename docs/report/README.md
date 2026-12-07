# Panduan Penyusunan Laporan UAS — Bike Sharing Forecasting

Direktori `docs/report/` ini berisi kerangka terstruktur Laporan UAS Praktikum Machine Learning 2026/2027 (**Bagian III: Prediksi/Regresi — LSTM vs Random Forest pada Dataset C: Bike Sharing**).

---

## 1. Daftar File Laporan

| File | Isi Utama | Status Pengisian |
|---|---|---|
| [`BAB_1_PENDAHULUAN.md`](BAB_1_PENDAHULUAN.md) | 1.1 Latar Belakang, 1.2 Rumusan Masalah, 1.3 Tujuan | Kerangka akademik siap disempurnakan |
| [`BAB_2_LANDASAN_TEORI.md`](BAB_2_LANDASAN_TEORI.md) | 2.1 Machine Learning s.d. 2.8 Evaluasi Model Regresi + Referensi Ilmiah Terverifikasi | Draf teori terverifikasi siap difinalisasi |
| [`BAB_3_METODOLOGI.md`](BAB_3_METODOLOGI.md) | 3.1 Deskripsi Dataset s.d. 3.9 Metode Evaluasi (sesuai kode & `configs/`) | Terisi sesuai konfigurasi aktual proyek |
| [`BAB_4_HASIL_DAN_PEMBAHASAN.md`](BAB_4_HASIL_DAN_PEMBAHASAN.md) | 4.1 Missing Value s.d. 4.10 Implementasi UI/UX + Tabel 6 Skenario + Slot Screenshot | Metrik aktual terisi; slot screenshot UI & interpretasi tambahan ditandai jelas |
| [`BAB_5_KESIMPULAN_DAN_SARAN.md`](BAB_5_KESIMPULAN_DAN_SARAN.md) | 5.1 Kesimpulan & 5.2 Saran | Terisi berdasarkan hasil eksperimen aktual |

---

## 2. Sumber Data Aktual untuk Pengisian & Verifikasi

Jangan pernah mengarang angka metrik, jumlah komponen PCA, atau waktu komputasi. Seluruh angka resmi berasal dari keluaran program berikut:

- **Validasi Dataset & Missing Value:** `reports/validation_report.json`, `docs/DATASET.md`
- **EDA & Statistik Deskriptif:** `reports/eda_summary.json`, `reports/eda_descriptive_stats.csv`, `reports/figures/01_*.png` s.d. `08_*.png`
- **Preprocessing & PCA (`MinMaxScaler`):** `reports/preprocessing_summary.json`, `docs/PREPROCESSING.md`
- **Hyperparameter Tuning (96 Trials):** `reports/metrics/tuning_summary.json`
- **Evaluasi 6 Skenario (Daily & Weekly):**
  - `reports/metrics/experiment_results_daily.csv`
  - `reports/metrics/experiment_results_weekly.csv`
  - `reports/metrics/experiment_results_all.json`
  - `reports/figures/09_scenario_comparison_daily.png` s.d. `12_actual_vs_predicted_weekly.png`
- **Ringkasan Eksperimen Terkurasi:** `EXPERIMENT_LOG.md`

---

## 3. Aturan Penulisan untuk Anggota Kelompok

1. Gunakan bahasa Indonesia akademik yang baku, konsisten, dan objektif.
2. Pertahankan pemisahan yang jelas antara **Validation Metrics** (digunakan untuk hyperparameter tuning & pemilihan model terbaik) dan **Test Metrics** (digunakan khusus untuk evaluasi akhir).
3. Setiap bagian yang membutuhkan aksi manual tambahan (misalnya tangkapan layar aplikasi Streamlit yang sedang berjalan, nama/NIM anggota, nomor kelas, atau pembahasan naratif tambahan) telah diberi penanda eksplisit:
   - `[PERLU DIISI BERDASARKAN HASIL EKSPERIMEN]`
   - `[SLOT SCREENSHOT UI/UX]`
4. Untuk menggabungkan ke dokumen akhir (Word/LaTeX/PDF), susun berurutan mulai dari `BAB_1` hingga `BAB_5`, tambahkan halaman sampul, lembar pengesahan, abstrak, daftar isi/tabel/gambar, serta lampiran kode/screenshot sesuai template kampus.
5. Pastikan referensi ilmiah yang ditambahkan hanya bersumber dari publikasi terverifikasi (DOI / penulis / tahun resmi).
