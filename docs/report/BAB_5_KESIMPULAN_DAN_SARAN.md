# BAB V – KESIMPULAN DAN SARAN

## 5.1 Kesimpulan

Berdasarkan seluruh tahapan pengembangan, audit, eksperimen enam skenario pada dua horizon prediksi, pengujian otomatis, serta implementasi antarmuka aplikasi pada proyek **Bike Sharing Forecasting**, dapat ditarik beberapa kesimpulan utama:

1. **Kepatuhan Pipeline Preprocessing & Pencegahan Data Leakage:**
   - Dataset UCI Bike Sharing (`day.csv`, 731 observasi harian, 0 *missing value* eksplisit, 1 anomali `hum = 0.0` yang diimputasi median *train-only*) berhasil diproses dengan pembagian kronologis 80% training (`467` Inner Train + `117` Validation) dan 20% testing (`147` hari).
   - Kolom `casual`, `registered`, dan `instant` sepenuhnya dikeluarkan dari fitur prediktor, dan seluruh transformator (`SimpleImputer`, `OneHotEncoder`, **`MinMaxScaler`**, serta **`PCA`**) di-fit hanya pada data Inner Train sehingga bebas dari *data leakage*.
2. **Hasil Feature Extraction Menggunakan PCA:**
   - Penerapan `PCA(n_components=0.95)` setelah `MinMaxScaler` mereduksi dimensi fitur dari `29` menjadi `11` komponen utama dengan *cumulative explained variance* sebesar **95,72%**.
   - PCA terbukti menurunkan galat prediksi secara nyata pada **Stacked LSTM** dan **Random Forest Regressor** di kedua horizon (termasuk penurunan Test RMSE sebesar `2.716,26` pada Stacked LSTM Weekly dan `1.023,93` pada Random Forest Weekly), sekaligus mempercepat durasi pelatihan Simple LSTM.
3. **Model Terbaik Berdasarkan Validation Metrics:**
   - **Daily Prediction (1 hari berikutnya):** **Skenario 1 — Simple LSTM (Tanpa PCA)** terpilih sebagai model terbaik berdasarkan Validation RMSE terendah (`Val RMSE = 1.044,01`), sekaligus meraih performa terbaik pada data uji (`Test MSE = 1.620.964,49`, `Test RMSE = 1.273,17`, `Test MAE = 951,62`, `Test sMAPE = 20,13%`).
   - **Weekly Prediction (total kumulatif 7 hari berikutnya):** **Skenario 3 — Simple LSTM (Dengan PCA)** terpilih sebagai model terbaik berdasarkan Validation RMSE terendah (`Val RMSE = 3.253,41`, dengan evaluasi uji `Test MSE = 54.309.020,90`, `Test RMSE = 7.369,47`, `Test MAE = 5.782,44`, `Test MAPE = 19,73%`, `Test sMAPE = 16,16%`).
   - Secara umum, keluarga model **LSTM** mengungguli **Random Forest Regressor** karena kemampuan jaringan saraf berulang dalam menangkap pola sekuensial dan mengekstrapolasi tren pertumbuhan permintaan tahun 2011→2012.
4. **Efisiensi Komputasi & Integrasi Aplikasi:**
   - Random Forest unggul dari sisi kecepatan pelatihan (`0,14` – `0,27` detik), sedangkan Simple LSTM memberikan kompromi akurasi dan kecepatan paling seimbang di lingkungan CPU (`6,59` – `15,20` detik training, `< 0,10` detik *inference*).
   - Aplikasi **Streamlit** (`app.py`) berhasil terintegrasi penuh dengan facade backend `src.api`, sehingga seluruh 6 skenario untuk prediksi harian dan mingguan, tabel evaluasi, visualisasi, serta rekomendasi model terbaik dapat digunakan secara interaktif dan dapat direproduksi.

---

## 5.2 Saran

Untuk pengembangan penelitian dan implementasi lanjutan di masa mendatang, disarankan beberapa hal berikut:

1. **Integrasi Data Prakiraan Cuaca Operasional:** Backend telah menyediakan *hook* `weather_forecast` pada `build_causal_features()`. Integrasi dengan API prakiraan cuaca nyata untuk hari `t+1..t+7` berpotensi menurunkan galat prediksi harian terutama saat terjadi perubahan cuaca ekstrem.
2. **Eksplorasi Model Deret Waktu Tambahan & Strategi Validasi:** Evaluasi berbasis *rolling-origin cross-validation* (*walk-forward validation*) dan pembandingan terhadap arsitektur lain seperti GRU, Temporal Convolutional Network (TCN), atau *gradient boosting* dengan *detrending* dapat memperkaya analisis generalisasi terhadap *distribution shift*.
3. **Pengembangan API Berbasis HTTP (REST):** Apabila aplikasi akan diintegrasikan dengan klien lintas bahasa atau perangkat bergerak, facade Python `src.api` dapat dibungkus dengan layanan REST API ringan seperti FastAPI tanpa mengubah logika inti ML.
4. **Konfirmasi Administratif & Penyempurnaan Laporan:** Anggota kelompok dapat melengkapi laporan akhir dengan tangkapan layar antarmuka Streamlit yang berjalan serta menyesuaikan format penyajian sesuai pedoman penulisan akhir mata kuliah.
