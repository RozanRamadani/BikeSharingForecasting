# BAB I – PENDAHULUAN

## 1.1 Latar Belakang

Sistem penyewaan sepeda bersama (*bike sharing system*) telah menjadi bagian penting dari infrastruktur transportasi perkotaan modern yang ramah lingkungan dan efisien. Pengelola sistem penyewaan sepeda dihadapkan pada tantangan operasional dalam menyeimbangkan ketersediaan unit sepeda di berbagai stasiun agar permintaan pengguna dapat terpenuhi tanpa menimbulkan penumpukan maupun kekurangan armada. Fluktuasi permintaan penyewaan sepeda sangat dipengaruhi oleh faktor temporal (musim, bulan, hari dalam seminggu, hari kerja, hari libur), tren pertumbuhan pengguna dari tahun ke tahun, serta kondisi cuaca (suhu, kelembapan, kecepatan angin, dan kondisi cuaca harian).

Untuk mendukung pengambilan keputusan operasional dan perencanaan kapasitas jangka pendek maupun menengah, diperlukan sistem prediksi berbasis *time series forecasting* yang mampu memproyeksikan jumlah penyewaan sepeda secara akurat. Dalam konteks **UAS Praktikum Machine Learning Tahun Akademik 2026/2027 (Bagian III: Prediksi/Regresi — LSTM)**, penelitian ini menggunakan **Dataset C: UCI Bike Sharing Dataset (`day.csv`)** untuk membangun dan mengevaluasi model prediksi jumlah total penyewaan sepeda (`cnt`) pada dua horizon peramalan, yaitu **Daily Prediction** (prediksi 1 hari berikutnya) dan **Weekly Prediction** (prediksi total kumulatif 7 hari berikutnya).

Pendekatan *Deep Learning* berbasis **Long Short-Term Memory (LSTM)**—baik dalam konfigurasi satu lapis (*Simple LSTM*) maupun berlapis (*Stacked LSTM*)—secara teoretis dirancang untuk menangkap ketergantungan sekuensial jangka pendek dan menengah pada data deret waktu. Sebagai pembanding dari paradigma *Machine Learning* klasik berbasis pohon keputusan, digunakan pula **Random Forest Regressor**. Selain membandingkan algoritma, proyek ini juga mengkaji dampak teknik ekstraksi fitur **Principal Component Analysis (PCA)** setelah normalisasi **MinMaxScaler** terhadap akurasi prediksi dan efisiensi waktu komputasi di lingkungan CPU-only. Seluruh alur dirancang dengan disiplin rekayasa *machine learning* modern—meliputi pembagian data kronologis 80/20, pencegahan kebocoran data (*data leakage*), *hyperparameter tuning* berbasis *validation split*, serta integrasi ke antarmuka aplikasi web interaktif menggunakan **Streamlit**.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah dalam proyek ini adalah sebagai berikut:

1. Bagaimana merancang alur *preprocessing* dan *feature engineering* data deret waktu (*time series*) pada dataset UCI Bike Sharing menggunakan `MinMaxScaler`, pembagian data kronologis 80/20, serta pencegahan *data leakage* (penghapusan fitur `casual`, `registered`, dan informasi masa depan)?
2. Bagaimana pengaruh penerapan ekstraksi fitur **Principal Component Analysis (PCA)** terhadap dimensi fitur, akurasi prediksi (MSE, RMSE, MAE, MAPE, sMAPE), dan efisiensi waktu komputasi pada model Simple LSTM, Stacked LSTM, dan Random Forest Regressor?
3. Bagaimana perbandingan performa keenam skenario eksperimen pada dua horizon prediksi yang berbeda, yakni **Daily Prediction** (1 hari berikutnya) dan **Weekly Prediction** (total kumulatif 7 hari berikutnya)?
4. Model dan skenario manakah yang memberikan performa terbaik secara objektif berdasarkan *validation metrics* untuk masing-masing horizon prediksi?
5. Bagaimana mengintegrasikan model terlatih dan *pipeline preprocessing* yang identik ke dalam aplikasi antarmuka web **Streamlit** yang mudah digunakan oleh pengguna akhir?

---

## 1.3 Tujuan

Tujuan dari pelaksanaan proyek ini adalah:

1. Membangun *pipeline* pengolahan data deret waktu yang bebas *data leakage* dengan pemeriksaan *missing value*, `MinMaxScaler` (di-fit khusus pada data pelatihan), pembagian kronologis 80% training dan 20% testing, serta ekstraksi fitur PCA.
2. Mengimplementasikan, melakukan *hyperparameter tuning*, melatih, dan mengevaluasi enam skenario eksperimen yang membandingkan **Simple LSTM**, **Stacked LSTM**, dan **Random Forest Regressor** (masing-masing tanpa PCA dan dengan PCA) pada horizon **Daily** dan **Weekly**.
3. Menganalisis perbandingan akurasi (MSE, RMSE, MAE, MAPE, sMAPE), dampak PCA, serta efisiensi waktu komputasi (*training time* dan *testing/inference time*) pada lingkungan CPU.
4. Menentukan rekomendasi model terbaik secara tidak bias menggunakan *validation metrics* secara terpisah untuk prediksi harian dan prediksi mingguan.
5. Mengembangkan aplikasi UI/UX berbasis **Streamlit** yang terintegrasi dengan backend Python (`src.api`) untuk menampilkan ringkasan dataset, evaluasi enam skenario, rekomendasi model terbaik, dan layanan prediksi harian maupun mingguan secara langsung.
