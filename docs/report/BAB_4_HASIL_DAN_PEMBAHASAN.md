# BAB IV – HASIL DAN PEMBAHASAN

> **Sumber Data Aktual:** Seluruh angka pada bab ini dihasilkan langsung dari eksekusi program yang tersimpan pada `reports/validation_report.json`, `reports/preprocessing_summary.json`, `reports/metrics/tuning_summary.json`, `reports/metrics/experiment_results_daily.csv`, `reports/metrics/experiment_results_weekly.csv`, dan `reports/metrics/experiment_results_all.json`.

---

## 4.1 Hasil Pemeriksaan Missing Value

Berdasarkan hasil validasi dataset (`src/data/validator.py`, `reports/validation_report.json`) terhadap `data/raw/day.csv` (`731` baris, `16` kolom, rentang `2011-01-01` s.d. `2012-12-31`):

- **Missing Value Eksplisit (`NaN`):** `0` nilai kosong pada seluruh 16 kolom.
- **Duplikat Baris & Duplikat Tanggal:** `0` duplikat baris dan `0` duplikat tanggal.
- **Kontinuitas Kronologis:** Seluruh `731` hari kalender (termasuk tahun kabisat 2012) terurut menaik secara monoton tanpa hari yang terlewat (`0` *missing calendar days*).
- **Konsistensi Target & Leakage Check:** Identitas `cnt == casual + registered` terpenuhi 100% pada 731 baris (`0` ketidaksesuaian), sehingga `casual` dan `registered` dipastikan wajib dihapus sebelum pemodelan.
- **Anomali Domain (`hum == 0.0`):** Ditemukan `1` observasi anomali kelembapan bernilai nol mutlak pada tanggal `2011-03-10` (`hum = 0.0`, `cnt = 623`) yang secara fisik tidak wajar (kemungkinan *sensor dropout*). Nilai ini ditandai sebagai `NaN` lalu diimputasi secara kausal menggunakan median data Inner Train (`0.634167`).

---

## 4.2 Hasil Preprocessing

Tahap *preprocessing* (`src/preprocessing/pipeline.py`, `reports/preprocessing_summary.json`) menghasilkan konfigurasi bebas *data leakage* sebagai berikut:

1. **Penghapusan Kolom Non-Prediktor/Leakage:** `instant`, `casual`, `registered`, serta tanggal mentah `dteday` tidak dimasukkan ke matriks fitur.
2. **Feature Engineering Kausal:** Membentuk `24` fitur kausal (kalender origin, pengkodean siklikal `sin`/`cos`, kalender deterministik `t+1`, cuaca historis origin `t`, lag target `cnt_origin`, `cnt_lag_1`, `cnt_lag_7`, `cnt_lag_14`, serta rata-rata bergerak `cnt_rolling_mean_7` dan `cnt_rolling_mean_14`). Setelah *one-hot encoding* kolom kategorikal `season` (4 kategori) dan `weathersit` (3 kategori), total dimensi fitur menjadi **`29` fitur**.
3. **Normalisasi `MinMaxScaler` (Train-Only):**
   - `MinMaxScaler(feature_range=(0.0, 1.0))` di-fit eksklusif pada baris Inner Train valid (`indeks 14..466`), lalu diterapkan pada Validation, Test, dan Inference menggunakan objek `FeaturePreprocessor` yang sama (`preprocessor.joblib`).
   - Rentang beberapa fitur utama pada Inner Train: `temp` (`0.0591` – `0.8492`), `hum` (`0.1879` – `0.9725`), `windspeed` (`0.0224` – `0.5075`), `cnt_origin` (`431` – `8.362`).
   - Untuk model LSTM (Skenario 1–4), target `cnt` diskalakan menggunakan `TargetScaler` berbasis `MinMaxScaler(feature_range=(0.0, 1.0), clip=False)` yang di-fit hanya pada `y_train`, dan hasil prediksi di-*inverse transform* kembali ke skala asli `cnt`.
4. **Dimensi Tensor Masukan (`window_size = 14` hari):**
   - **Daily (`t+1`):** Train = `439` sampel (`2011-01-29` s.d. `2012-04-11`), Val = `117` sampel (`2012-04-12` s.d. `2012-08-06`), Test = `147` sampel (`2012-08-07` s.d. `2012-12-31`).
   - **Weekly (`sum t+1..t+7`):** Train = `433` sampel, Val = `111` sampel, Test = `141` sampel (`2012-08-07..2012-08-13` s.d. `2012-12-25..2012-12-31`).

---

## 4.3 Hasil Feature Extraction

Penerapan **PCA** (`n_components=0.95`, `svd_solver="full"`, `random_state=42`) setelah `MinMaxScaler` (khusus Skenario 3, 4, dan 6; di-fit hanya pada Inner Train) mereduksi dimensi fitur dari **`29` fitur menjadi `11` komponen utama** (*principal components*) dengan total ***cumulative explained variance* sebesar `95,72%` (`0.957204`)**.

| Komponen Utama | Explained Variance Ratio | Cumulative Explained Variance |
|---|---:|---:|
| PC1 | 21,86% (`0.218614`) | 21,86% |
| PC2 | 15,86% (`0.158631`) | 37,72% |
| PC3 | 14,32% (`0.143212`) | 52,05% |
| PC4 | 13,58% (`0.135775`) | 65,62% |
| PC5 | 10,22% (`0.102209`) | 75,84% |
| PC6 | 7,41% (`0.074076`) | 83,25% |
| PC7 | 6,12% (`0.061223`) | 89,37% |
| PC8 | 2,30% (`0.023041`) | 91,68% |
| PC9 | 1,67% (`0.016746`) | 93,35% |
| PC10 | 1,27% (`0.012747`) | 94,63% |
| PC11 | 1,09% (`0.010931`) | **95,72%** |

Reduksi dari 29 ke 11 dimensi berarti pengurangan dimensi fitur sebesar **62,07%** sambil tetap mempertahankan lebih dari 95% informasi varians data pelatihan.

---

## 4.4 Hasil Hyperparameter Tuning

Seluruh **96 tuning trials** (`24` Simple LSTM + `24` Stacked LSTM + `48` Random Forest) dieksekusi strictly pada Inner Train dan Validation (`reports/metrics/tuning_summary.json`) tanpa pernah menyentuh data testing. Konfigurasi terbaik terpilih berdasarkan **Validation RMSE terendah**:

### Tabel 4.1 Hyperparameter Terbaik — Daily Prediction

| Skenario | Model | PCA | Hyperparameter Terpilih | Val RMSE | Waktu Tuning (s) |
|---:|---|---|---|---:|---:|
| 1 | Simple LSTM | Tidak | `units=64, dropout=0.2, lr=0.001, bs=16 (best_epoch=46/58)` | **1.044,01** | 73,14 |
| 2 | Stacked LSTM | Tidak | `units=[64, 32], dropout=0.2, lr=0.001, bs=32 (best_epoch=26/38)` | 1.076,94 | 71,46 |
| 3 | Simple LSTM | Ya | `units=64, dropout=0.2, lr=0.003, bs=32 (best_epoch=22/29)` | 1.060,38 | 58,09 |
| 4 | Stacked LSTM | Ya | `units=[64, 32], dropout=0.3, lr=0.003, bs=16 (best_epoch=15/27)` | 1.080,50 | 65,74 |
| 5 | Random Forest | Tidak | `n_est=200, max_depth=None, min_split=10, min_leaf=4, max_feat="sqrt"` | 1.421,77 | 3,98 |
| 6 | Random Forest | Ya | `n_est=200, max_depth=6, min_split=5, min_leaf=2, max_feat=1.0` | 1.146,72 | 3,92 |

### Tabel 4.2 Hyperparameter Terbaik — Weekly Prediction

| Skenario | Model | PCA | Hyperparameter Terpilih | Val RMSE | Waktu Tuning (s) |
|---:|---|---|---|---:|---:|
| 1 | Simple LSTM | Tidak | `units=64, dropout=0.2, lr=0.003, bs=32 (best_epoch=21/33)` | 3.419,68 | 48,81 |
| 2 | Stacked LSTM | Tidak | `units=[64, 32], dropout=0.3, lr=0.003, bs=16 (best_epoch=2/14)` | 3.265,14 | 60,24 |
| 3 | Simple LSTM | Ya | `units=64, dropout=0.1, lr=0.001, bs=32 (best_epoch=16/28)` | **3.253,41** | 58,58 |
| 4 | Stacked LSTM | Ya | `units=[64, 32], dropout=0.3, lr=0.003, bs=16 (best_epoch=5/17)` | 3.295,73 | 62,07 |
| 5 | Random Forest | Tidak | `n_est=100, max_depth=10, min_split=5, min_leaf=2, max_feat=0.7` | 7.694,24 | 4,00 |
| 6 | Random Forest | Ya | `n_est=100, max_depth=6, min_split=2, min_leaf=1, max_feat=1.0` | 5.082,24 | 3,99 |

---

## 4.5 Hasil Training dan Testing

### Tabel 4.3 Hasil Evaluasi Lengkap — Daily Prediction (`cnt[t+1]`, Test `n = 147`)

| Sken. | Model | PCA | Fitur | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train Time (s) | Testing Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Simple LSTM** | Tidak | 29 | **1.044,01** | **1.620.964,49** | **1.273,17** | **951,62** | 211,75% | **20,13%** | 15,1964 | 0,0948 |
| 2 | Stacked LSTM | Tidak | 29 | 1.076,94 | 2.224.116,84 | 1.491,35 | 1.177,33 | 219,05% | 24,11% | 11,8602 | 0,0968 |
| 3 | Simple LSTM | Ya | 11 | 1.060,38 | 1.825.749,23 | 1.351,20 | 1.043,68 | 221,62% | 21,67% | 6,8325 | 0,0942 |
| 4 | Stacked LSTM | Ya | 11 | 1.080,50 | 2.081.046,64 | 1.442,58 | 1.121,67 | 221,26% | 23,10% | 11,9645 | 0,0903 |
| 5 | Random Forest | Tidak | 29 | 1.421,77 | 2.708.975,85 | 1.645,90 | 1.424,89 | **190,62%** | 28,38% | 0,2507 | 0,0494 |
| 6 | Random Forest | Ya | 11 | 1.146,72 | 2.664.028,44 | 1.632,19 | 1.287,57 | 207,62% | 25,45% | 0,2670 | **0,0467** |

> **Catatan Metodologis MAPE Daily:** Tingginya angka MAPE harian (`190,62%` – `221,62%`) pada seluruh model disebabkan oleh satu kejadian cuaca ekstrem dalam data uji, yaitu tanggal `2012-10-29` (Badai Hurricane Sandy, `cnt = 22`). Sesuai prinsip anti-*cherry-picking*, observasi tersebut tetap dipertahankan; oleh karena itu **sMAPE (`20,13%` – `28,38%`)** disertakan sebagai metrik persentase pendamping yang lebih stabil.

### Tabel 4.4 Hasil Evaluasi Lengkap — Weekly Prediction (`sum(cnt[t+1:t+8])`, Test `n = 141`)

| Sken. | Model | PCA | Fitur | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train Time (s) | Testing Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Simple LSTM | Tidak | 29 | 3.419,68 | **51.066.101,92** | **7.146,05** | **5.251,50** | **18,91%** | **14,83%** | 7,5850 | 0,0889 |
| 2 | Stacked LSTM | Tidak | 29 | 3.265,14 | 104.372.157,85 | 10.216,27 | 8.678,24 | 23,84% | 25,88% | 7,5656 | 0,0997 |
| **3** | **Simple LSTM** | **Ya** | **11** | **3.253,41** | 54.309.020,90 | 7.369,47 | 5.782,44 | 19,73% | 16,16% | 6,5913 | 0,0986 |
| 4 | Stacked LSTM | Ya | 11 | 3.295,73 | 56.250.182,45 | 7.500,01 | 6.201,83 | 19,98% | 17,29% | 8,4848 | 0,1112 |
| 5 | Random Forest | Tidak | 29 | 7.694,24 | 129.839.147,29 | 11.394,70 | 10.140,71 | 26,84% | 27,19% | 0,1451 | **0,0322** |
| 6 | Random Forest | Ya | 11 | 5.082,24 | 107.552.904,27 | 10.370,77 | 8.727,36 | 26,02% | 22,98% | **0,1399** | 0,0364 |

*(Gambar visualisasi perbandingan tersedia pada `reports/figures/09_scenario_comparison_daily.png`, `10_scenario_comparison_weekly.png`, `11_actual_vs_predicted_daily.png`, dan `12_actual_vs_predicted_weekly.png`.)*

---

## 4.6 Perbandingan Enam Skenario

1. **Keunggulan Konsisten Keluarga LSTM atas Random Forest:**
   - Pada kedua horizon, seluruh model berbasis LSTM (Skenario 1–4) mencapai Validation RMSE yang jauh lebih rendah dibanding Random Forest (Skenario 5–6). Hal ini disebabkan oleh tren pertumbuhan jumlah penyewaan tahun 2011→2012 (+64,43% rata-rata harian): rata-rata `cnt` pada test set (`5.897,80`) jauh lebih tinggi daripada train set (`4.153,60`), dan algoritma berbasis pohon keputusan seperti Random Forest tidak dapat mengekstrapolasi prediksi melampaui nilai target maksimum yang pernah diamati di daun pelatihan.
2. **Simple LSTM vs. Stacked LSTM:**
   - Dengan ukuran dataset harian yang relatif ringkas (`439` sampel latih Daily dan `433` sampel latih Weekly), arsitektur **Simple LSTM** (1 lapis LSTM) menunjukkan keseimbangan kapasitas dan regularisasi terbaik dibandingkan Stacked LSTM yang memiliki jumlah parameter lebih besar dan lebih rentan berhenti lebih awal (*early stopping*) atau mengalami *overfitting*.
3. **Pemilihan Model Terbaik (Berbasis Validation Metrics):**
   - **Daily Prediction Terbaik (Unbiased Selection):** **Skenario 1 — Simple LSTM (Tanpa PCA)** dengan `Val RMSE = 1.044,01` dan `Test RMSE = 1.273,17` (`Test MAE = 951,62`, `Test sMAPE = 20,13%`).
   - **Weekly Prediction Terbaik (Unbiased Selection):** **Skenario 3 — Simple LSTM (Dengan PCA)** dengan `Val RMSE = 3.253,41` dan `Test RMSE = 7.369,47` (`Test MAE = 5.782,44`, `Test MAPE = 19,73%`, `Test sMAPE = 16,16%`). Sebagai catatan pembanding retrospektif, pada data uji Skenario 1 (Simple LSTM Tanpa PCA) mencatat Test RMSE sedikit lebih rendah (`7.146,05`), namun pemilihannya tidak boleh didasarkan pada data uji.

---

## 4.7 Perbandingan Daily dan Weekly Prediction

- **Perbedaan Skala Target:** Prediksi harian memodelkan `cnt[t+1]` dengan rata-rata sekitar `4.504` sepeda/hari, sedangkan prediksi mingguan memodelkan akumulasi 7 hari `sum(cnt[t+1:t+8])` pada skala ~`31.000`–`48.000` sepeda/minggu. Oleh karena itu nilai absolut RMSE/MAE mingguan secara alami berada pada orde ~5–7 kali lebih besar daripada harian.
- **Stabilitas Persentase Galat:** Secara relatif, prediksi mingguan menghasilkan **MAPE yang jauh lebih stabil (`18,91%` – `26,84%`) dan sMAPE lebih rendah (`14,83%` – `27,19%`)** dibandingkan prediksi harian (`sMAPE 20,13%` – `28,38%`), karena agregasi 7 hari meredam fluktuasi ekstrem satu hari tunggal (seperti badai atau hari libur mendadak).
- **Perbedaan Model Optimal:** Untuk Daily, mempertahankan seluruh 29 fitur asli (Skenario 1) memberikan sinyal jangka sangat pendek paling tajam; sedangkan untuk Weekly, kompresi PCA (Skenario 3) membantu menstabilkan generalisasi validasi pada agregasi 7 hari.

---

## 4.8 Analisis Pengaruh PCA

Perbandingan langsung antara varian **Tanpa PCA (29 fitur)** dan **Dengan PCA (11 komponen utama, 95,72% varians)**:

| Horizon | Model | Test RMSE Tanpa PCA | Test RMSE Dengan PCA | Selisih (PCA − No PCA) | Train Time Tanpa PCA (s) | Train Time Dengan PCA (s) |
|---|---|---:|---:|---:|---:|---:|
| Daily | Simple LSTM | 1.273,17 | 1.351,20 | `+78,03` | 15,20 | **6,83** |
| Daily | Stacked LSTM | 1.491,35 | **1.442,58** | `-48,76` | 11,86 | 11,96 |
| Daily | Random Forest | 1.645,90 | **1.632,19** | `-13,71` | 0,25 | 0,27 |
| Weekly | Simple LSTM | 7.146,05 | 7.369,47 | `+223,41` | 7,59 | **6,59** |
| Weekly | Stacked LSTM | 10.216,27 | **7.500,01** | **`-2.716,26`** | 7,57 | 8,48 |
| Weekly | Random Forest | 11.394,70 | **10.370,77** | **`-1.023,93`** | 0,15 | **0,14** |

Temuan utama pengaruh PCA:
1. **PCA meningkatkan performa secara signifikan pada Stacked LSTM dan Random Forest** pada kedua horizon (terutama penurunan Test RMSE sebesar `-2.716,26` pada Stacked LSTM Weekly dan `-1.023,93` pada Random Forest Weekly, serta penurunan Val RMSE Random Forest dari `1.421,77` → `1.146,72` pada Daily dan `7.694,24` → `5.082,24` pada Weekly), karena PCA menghilangkan multikolinearitas kuat (misalnya `temp` vs `atemp`, $r = 0,9917$) dan mengurangi kompleksitas ruang masukan.
2. Pada **Simple LSTM**, model tanpa PCA unggul tipis pada Test RMSE (baik Daily maupun Weekly) karena kapasitas satu lapis LSTM sudah cukup teregularisasi oleh Dropout, namun **Simple LSTM + PCA (Skenario 3)** tetap meraih Validation RMSE terbaik untuk horizon Weekly sekaligus mempercepat pelatihan Daily lebih dari 2× (`15,20 s` → `6,83 s`).

---

## 4.9 Analisis Efisiensi Waktu Komputasi

Seluruh eksperimen dijalankan pada lingkungan **CPU-only** tanpa akselerasi GPU:

- **Random Forest Regressor (Skenario 5–6):** Jauh paling cepat dalam pelatihan (`0,14` – `0,27 detik` untuk model final; `~3,9` – `4,0 detik` untuk 12 tuning trials) dan pengujian (`0,032` – `0,049 detik`), namun memiliki galat prediksi tertinggi.
- **Simple LSTM (Skenario 1 & 3):** Membutuhkan waktu pelatihan final moderat (`6,59` – `15,20 detik`), dengan waktu *inference* seluruh test set di bawah `0,10 detik` (`0,089` – `0,099 detik`). Penerapan PCA menurunkan durasi pelatihan Simple LSTM secara nyata (`15,20 s` → `6,83 s` pada Daily; `7,59 s` → `6,59 s` pada Weekly).
- **Stacked LSTM (Skenario 2 & 4):** Membutuhkan waktu pelatihan `7,57` – `11,96 detik` dan waktu *inference* `0,090` – `0,111 detik`, serta waktu tuning total paling tinggi (`60` – `71 detik` per skenario).
- **Trade-off Akurasi vs Efisiensi:** Simple LSTM menawarkan rasio akurasi terhadap waktu komputasi paling optimal pada perangkat CPU standar, dengan waktu prediksi *real-time* kurang dari 100 milidetik.

---

## 4.10 Implementasi UI/UX

Aplikasi antarmuka pengguna dibangun menggunakan **Streamlit** (`app.py` dan adapter `src/ui_service.py`) yang terhubung langsung ke facade backend `src.api` tanpa duplikasi *pipeline preprocessing* dan tanpa memicu *retraining* dari UI.

Fitur utama yang telah diimplementasikan dan diuji:
1. **Halaman Dashboard:** Menampilkan judul aplikasi *Bike Sharing Forecasting*, deskripsi proyek UAS, statistik dataset UCI `day.csv`, grafik tren historis `cnt`, ringkasan keenam skenario, dan ringkasan rekomendasi model terbaik.
2. **Halaman Prediksi:** Mendukung pemilihan horizon (**Daily** vs **Weekly**) dan seluruh **6 skenario model** dengan tiga mode input:
   - *Simulasi Jendela Historis* (memilih tanggal origin `t` dan menyesuaikan parameter cuaca/kalender/cnt hari origin).
   - *Backtesting Test Split Kronologis* (menampilkan grafik Aktual vs Prediksi dan residual).
   - *Unggah CSV Historis* (dilengkapi tombol unduh template CSV serta validasi & pesan galat terstruktur).
3. **Halaman Evaluasi Model:** Menyajikan tabel lengkap MSE, RMSE, MAE, MAPE, sMAPE, Training Time, Testing Time, pemisahan metrik Validation vs Testing, grafik batang perbandingan 6 skenario, dan analisis pengaruh PCA.
4. **Halaman Rekomendasi Model Terbaik:** Menampilkan rekomendasi model terbaik secara terpisah untuk Daily (Skenario 1) dan Weekly (Skenario 3) berdasarkan **Validation RMSE**, lengkap dengan peringkat seluruh skenario.

### Slot Dokumentasi Visual UI/UX (Untuk Dilengkapi Anggota Kelompok)

- `[SLOT SCREENSHOT UI/UX]` **Gambar 4.X — Tampilan Halaman Dashboard Aplikasi Streamlit**  
  *(Jalankan `streamlit run app.py`, lalu ambil tangkapan layar penuh halaman Dashboard.)*
- `[SLOT SCREENSHOT UI/UX]` **Gambar 4.X — Tampilan Halaman Prediksi (Daily & Weekly Prediction)**  
  *(Ambil tangkapan layar hasil prediksi harian dan hasil prediksi total mingguan beserta grafik perbandingan.)*
- `[SLOT SCREENSHOT UI/UX]` **Gambar 4.X — Tampilan Halaman Evaluasi Model & Grafik Perbandingan 6 Skenario**  
  *(Ambil tangkapan layar tabel evaluasi dan grafik batang perbandingan RMSE & waktu komputasi.)*
- `[SLOT SCREENSHOT UI/UX]` **Gambar 4.X — Tampilan Halaman Rekomendasi Model Terbaik**  
  *(Ambil tangkapan layar panel rekomendasi terpisah untuk Daily dan Weekly berbasis Validation RMSE.)*

*(Opsional: `[PERLU DIISI BERDASARKAN HASIL EKSPERIMEN]` — tambahkan pembahasan naratif kualitatif apabila terdapat pengujian demonstrasi langsung di kelas atau umpan balik dosen.)*
