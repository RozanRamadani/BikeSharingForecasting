# BAB II – LANDASAN TEORI

## 2.1 Machine Learning

*Machine Learning* adalah cabang kecerdasan buatan yang mempelajari algoritma dan model statistik agar sistem komputer mampu mempelajari pola dari data historis tanpa diprogram secara eksplisit untuk setiap aturan keputusan (Mitchell, 1997). Dalam paradigma *supervised learning*, model mempelajari fungsi pemetaan $\hat{y} = f(\mathbf{x}; \theta)$ dari pasangan fitur masukan $\mathbf{x}$ dan label target $y$. Apabila target $y \in \mathbb{R}$ bernilai kontinu (seperti jumlah penyewaan sepeda), permasalahan tersebut termasuk ke dalam kategori **regresi** (*regression*).

---

## 2.2 Data Preprocessing

*Data preprocessing* merupakan tahap fundamental untuk memastikan kualitas data sebelum masuk ke tahap pemodelan. Tahapan ini mencakup validasi skema, pemeriksaan nilai kosong (*missing value*), deteksi anomali domain, pengkodean variabel kategorikal (*one-hot encoding*), rekayasa fitur (*feature engineering*), serta penskalaan fitur (*feature scaling*). Pada data deret waktu, seluruh transformator statistik (seperti imputer, scaler, dan PCA) **wajib di-fit hanya pada data pelatihan** dan diterapkan ke data validasi, data uji, maupun data *inference* menggunakan parameter yang sama agar tidak terjadi *data leakage* (Kaufman et al., 2012).

---

## 2.3 MinMaxScaler

**MinMaxScaler** adalah metode normalisasi linier yang mengubah rentang nilai setiap fitur ke dalam interval tertentu, secara baku $[0, 1]$, menggunakan nilai minimum dan maksimum yang dihitung dari data pelatihan:

$$
x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}
$$

Di mana $x_{\min}$ dan $x_{\max}$ masing-masing adalah nilai minimum dan maksimum fitur pada data pelatihan. Normalisasi menggunakan `MinMaxScaler` sangat penting untuk jaringan saraf tiruan seperti LSTM karena menyamakan skala gradien antar fitur dan mempercepat konvergensi optimasi berbasis gradien (seperti Adam), serta menjaga stabilitas fungsi aktivasi gerbang (*sigmoid* dan *tanh*). Untuk data uji atau masa depan yang nilainya dapat melampaui rentang pelatihan (misalnya akibat tren naik pada data deret waktu), `MinMaxScaler` tanpa pemotongan (`clip=False`) tetap memetakan nilai secara linier dan memungkinkan *inverse transform* eksak kembali ke skala asli.

---

## 2.4 Principal Component Analysis (PCA)

**Principal Component Analysis (PCA)** adalah teknik ekstraksi fitur dan reduksi dimensi linier yang mentransformasikan sekumpulan variabel berkorelasi menjadi sekumpulan variabel baru yang saling ortogonal (tidak berkorelasi) yang disebut *principal components* (Jolliffe, 2002). Secara matematis, PCA mencari arah proyeksi ortogonal yang memaksimumkan varians data melalui dekomposisi nilai eigen matriks kovarians atau *Singular Value Decomposition* (SVD) pada matriks fitur terpusat.

Dalam implementasi `scikit-learn`, parameter `n_components=0.95` dengan `svd_solver="full"` secara otomatis mempertahankan jumlah komponen utama minimum yang menangkap setidaknya 95% total varians data pelatihan. Manfaat PCA antara lain mereduksi multikolinearitas (misalnya korelasi tinggi antara `temp` dan `atemp`) dan menurunkan dimensi masukan model, namun memiliki potensi konsekuensi berupa berkurangnya interpretabilitas fitur individual serta perubahan karakteristik pemisahan sumbu (*axis-aligned splits*) pada model berbasis pohon seperti Random Forest.

---

## 2.5 Time Series Forecasting

*Time series forecasting* adalah proses memprediksi nilai masa depan suatu variabel berdasarkan urutan observasi historis yang terindeks secara kronologis (Hyndman & Athanasopoulos, 2021). Berbeda dengan data tabular i.i.d., data deret waktu memiliki sifat autokorelasi, tren, dan musiman (*seasonality*). Oleh karena itu:

1. Pembagian data pelatihan, validasi, dan pengujian harus dilakukan secara **kronologis** (data awal untuk pelatihan, data akhir untuk pengujian), bukan acak (*random split*).
2. Konstruksi fitur (*lag*, *rolling statistics*) dan target harus mematuhi **kausalitas temporal**: prediksi pada origin waktu $t$ hanya boleh memanfaatkan informasi yang tersedia hingga waktu $t$.
3. Pendekatan *sliding window* membentuk tensor sekuens masukan $[t - L + 1, \dots, t]$ sepanjang $L$ langkah waktu untuk memprediksi horizon target satu langkah ($y_{t+1}$) maupun agregat beberapa langkah ($\sum_{k=1}^{7} y_{t+k}$).

---

## 2.6 Long Short-Term Memory (LSTM)

**Long Short-Term Memory (LSTM)** adalah arsitektur *Recurrent Neural Network* (RNN) yang diperkenalkan oleh Hochreiter & Schmidhuber (1997) untuk mengatasi masalah *vanishing gradient* saat mempelajari ketergantungan jangka panjang pada data sekuensial. Setiap sel LSTM memiliki *cell state* $c_t$ dan tiga mekanisme gerbang (*gates*):

- **Forget gate ($f_t$):** menentukan informasi dari *cell state* sebelumnya yang perlu dibuang:
  $$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$
- **Input gate ($i_t$) & candidate state ($\tilde{c}_t$):** menentukan informasi baru yang disimpan ke dalam *cell state*:
  $$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \quad \tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$$
- **Pembaruan *cell state* ($c_t$):**
  $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
- **Output gate ($o_t$) & *hidden state* ($h_t$):**
  $$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(c_t)$$

Pada penelitian ini dibandingkan dua varian arsitektur LSTM:
1. **Simple LSTM:** terdiri atas satu lapisan LSTM (`return_sequences=False`) yang diikuti regularisasi *Dropout* dan lapisan keluaran *Dense(1)*.
2. **Stacked LSTM:** terdiri atas dua atau lebih lapisan LSTM bertumpuk, di mana lapisan menengah mengembalikan seluruh urutan *hidden state* (`return_sequences=True`) untuk mengekstraksi representasi temporal hierarkis yang lebih abstrak sebelum lapisan LSTM akhir dan *Dense(1)*.

---

## 2.7 Random Forest Regression

**Random Forest Regressor** adalah algoritma *ensemble learning* berbasis *bagging* (*bootstrap aggregating*) yang menggabungkan prediksi dari banyak pohon keputusan regresi (*decision trees*) yang dilatih pada sampel bootstrap berbeda dan pemilihan acak subset fitur di setiap titik pemisahan (*split*) (Breiman, 2001). Prediksi akhir diperoleh melalui rata-rata seluruh pohon:

$$
\hat{y}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})
$$

Random Forest dikenal cepat dilatih pada CPU, tahan terhadap *noise*, dan mampu menangkap interaksi non-linier antar fitur tabular. Namun, karena setiap daun pohon hanya menghasilkan rata-rata target pelatihan di wilayah daun tersebut, Random Forest memiliki keterbatasan intrinsik dalam melakukan ekstrapolasi di luar rentang target pelatihan pada deret waktu yang memiliki tren pertumbuhan kuat.

---

## 2.8 Evaluasi Model Regresi

Untuk mengevaluasi kinerja model regresi secara komprehensif pada skala asli target `cnt`, digunakan metrik berikut:

1. **Mean Squared Error (MSE):**
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
2. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
3. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
4. **Mean Absolute Percentage Error (MAPE):**
   $$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right| \quad (y_i \neq 0)$$
5. **Symmetric Mean Absolute Percentage Error (sMAPE)** *(metrik pendamping ketika terdapat nilai aktual ekstrem mendekati nol)*:
   $$\text{sMAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \frac{2 |y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$$
6. **Efisiensi Waktu Komputasi:** diukur menggunakan *wall-clock timer* presisi tinggi (`time.perf_counter()`) untuk **Training Time** (durasi pelatihan model final) dan **Testing / Inference Time** (durasi prediksi pada data uji).

---

## Referensi Ilmiah Terverifikasi

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2–3), 113–127. https://doi.org/10.1007/s13748-013-0040-3 *(Sumber resmi UCI Bike Sharing Dataset)*
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer-Verlag. https://doi.org/10.1007/b98835
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(4), 1–21. https://doi.org/10.1145/2382577.2382579
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
