# BAB III – METODOLOGI

## 3.1 Deskripsi Dataset

Penelitian ini menggunakan **UCI Bike Sharing Dataset** (*Dataset C*, Fanaee-T & Gama, 2014) yang diunduh dari sumber resmi UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`), khususnya berkas harian `data/raw/day.csv`.

- **Jumlah Observasi:** `731` baris harian (mencakup seluruh hari kalender dari `2011-01-01` hingga `2012-12-31`, termasuk tahun kabisat 2012, dengan `0` hari kalender yang hilang).
- **Jumlah Kolom Mentah:** `16` kolom (`instant`, `dteday`, `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `casual`, `registered`, `cnt`).
- **Integritas & Immutabilitas:** Berkas mentah `data/raw/day.csv` dijaga *read-only* dengan checksum SHA-256 `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be`.

---

## 3.2 Input Features dan Output Features

### Kolom yang Dikecualikan (Pencegahan Data Leakage)
- `casual` dan `registered`: **wajib dihapus** sebelum rekayasa fitur karena secara matematis memenuhi identitas eksak `casual + registered = cnt` pada seluruh 731 baris (penggunaannya sebagai prediktor akan menyebabkan *direct target leakage*).
- `instant`: nomor urut rekaman, dihapus untuk mencegah penghafalan indeks.
- `dteday`: digunakan khusus sebagai indeks kronologis dan derivasi atribut kalender deterministik, tidak dimasukkan sebagai string mentah.
- **Cuaca aktual masa depan (`t+1..t+7`):** tidak pernah dipakai sebagai prediktor karena belum diketahui pada waktu origin prediksi `t`.

### Input Features Kausal (24 Fitur Rekayasa → 29 Fitur Terkodekan)
Seluruh fitur masukan pada waktu origin `t` hanya memanfaatkan informasi hingga waktu `t`:
1. **Kalender pada origin `t`:** `yr`, `holiday`, `workingday`, `season` (*one-hot* 4 kolom), `weathersit` (*one-hot* 3 kolom yang teramati pada data latih).
2. **Pengkodean siklikal pada origin `t`:** `mnth_sin`, `mnth_cos`, `weekday_sin`, `weekday_cos`.
3. **Kalender deterministik `t + 1` (diturunkan murni dari tanggal `dteday[t] + 1 hari`):** `next_day_mnth_sin`, `next_day_mnth_cos`, `next_day_weekday_sin`, `next_day_weekday_cos`, `next_day_is_weekend`.
4. **Cuaca historis pada origin `t`:** `temp`, `atemp`, `hum`, `windspeed`.
5. **Riwayat target kausal ($\le t$):** `cnt_origin` (`cnt[t]`), `cnt_lag_1`, `cnt_lag_7`, `cnt_lag_14`, `cnt_rolling_mean_7`, `cnt_rolling_mean_14`.

### Output Features (Target Prediksi)
1. **Daily Prediction (`horizon="daily"`):**
   $$y_{\text{daily}}(t) = \text{cnt}[t + 1]$$
   Memprediksi jumlah total penyewaan sepeda pada **1 hari berikutnya**.
2. **Weekly Prediction (`horizon="weekly"`):**
   $$y_{\text{weekly}}(t) = \sum_{k=1}^{7} \text{cnt}[t + k]$$
   Memprediksi **total kumulatif jumlah penyewaan sepeda selama 7 hari berikutnya** (bukan rata-rata harian dan bukan tujuh prediksi harian terpisah).

---

## 3.3 Data Preprocessing

Alur *preprocessing* diimplementasikan pada `src/features/engineering.py`, `src/preprocessing/transformers.py`, dan `src/preprocessing/pipeline.py` dengan urutan ketat sesuai ketentuan modul UAS:

1. **Pemeriksaan Missing Value & Anomali Domain:**
   - Memeriksa nilai `NaN`, duplikat baris, duplikat tanggal, urutan kronologis, serta nilai negatif melalui `src/data/validator.py`.
   - Nilai ekstrem tidak wajar `hum == 0.0` (1 observasi pada `2011-03-10`) ditandai sebagai `NaN` (`treat_zero_humidity_as_missing: true`) lalu diimputasi menggunakan median fitur dari data **Inner Train saja** (`SimpleImputer(strategy="median")`).
2. **Pengkodean Kategorikal:**
   - Kolom `season` dan `weathersit` diimputasi modus (*most_frequent*) dan dikodekan dengan `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` yang di-fit hanya pada Inner Train. Total fitur setelah encoding menjadi **29 fitur**.
3. **Normalisasi dengan `MinMaxScaler`:**
   - Sesuai modul UAS, seluruh 29 fitur prediktor dinormalisasi ke rentang $[0, 1]$ menggunakan `MinMaxScaler(feature_range=(0.0, 1.0))` yang di-fit **eksklusif pada data Inner Train** (`baris 14..466`), kemudian diterapkan dengan `.transform()` ke data Validation, Testing, dan Inference.
   - Untuk model LSTM (Simple LSTM & Stacked LSTM), variabel target `cnt` juga diskalakan menggunakan `TargetScaler` berbasis `MinMaxScaler(feature_range=(0.0, 1.0), clip=False)` yang di-fit eksklusif pada `y_train`, dan seluruh prediksi di-*inverse transform* kembali ke skala asli `cnt` sebelum evaluasi. Model Random Forest menggunakan target `cnt` asli karena sifatnya yang invarian terhadap skala target.
4. **Konstruksi Input Sekuens & Tabular:**
   - **LSTM (Skenario 1–4):** *sliding window* sepanjang `window_size = 14` hari (`[t - 13 .. t]`) membentuk tensor 3D `(n_samples, 14, d)`.
   - **Random Forest (Skenario 5–6):** vektor fitur tabular 2D `(n_samples, d)` pada origin `t` yang sudah memuat lag (`0, 1, 7, 14`) dan *rolling mean* (`7, 14`).

---

## 3.4 Pembagian Data Training dan Testing

Pembagian data dilakukan secara **kronologis ketat tanpa pengacakan** (*chronological split*, `configs/default.yaml`) sebelum seluruh transformator statistik di-fit:

| Split | Indeks Baris (Inklusif) | Jumlah Baris | Rentang Tanggal | Peran |
|---|---:|---:|---|---|
| **Outer Train (80%)** | `0 .. 583` | `584` | `2011-01-01` s.d. `2012-08-06` | Pelatihan + Validasi Kronologis |
| — **Inner Train (80% dari Train)** | `0 .. 466` | `467` | `2011-01-01` s.d. `2012-04-11` | **Exclusive fit split** (imputer, encoder, MinMaxScaler, PCA, bobot model) |
| — **Validation (20% dari Train)** | `467 .. 583` | `117` | `2012-04-12` s.d. `2012-08-06` | *Early stopping*, *hyperparameter tuning*, dan pemilihan model terbaik |
| **Test (20%)** | `584 .. 730` | `147` | `2012-08-07` s.d. `2012-12-31` | Evaluasi akhir yang terisolasi penuh |

Jumlah sampel evaluasi efektif setelah mempertimbangkan *lookback* dan horizon:
- **Daily (`t + 1`):** Train = `439`, Validation = `117`, Test = `147`.
- **Weekly (`sum t+1..t+7`):** Train = `433`, Validation = `111`, Test = `141`.

---

## 3.5 Feature Extraction Menggunakan PCA

Pada skenario dengan PCA (**Skenario 3, 4, dan 6**), `PCA` diterapkan **tepat setelah `MinMaxScaler`**:
- Konfigurasi: `PCA(n_components=0.95, svd_solver="full", random_state=42)`.
- Pemasangan (*fitting*): hanya menggunakan matriks fitur Inner Train yang telah dinormalisasi (`baris 14..466`), tanpa pernah menyentuh data Validation, Testing, maupun target `cnt`.
- Transformasi data Validation, Testing, dan Inference menggunakan objek `FeaturePreprocessor` terpersistensi (`preprocessor.joblib`) yang identik.

---

## 3.6 Arsitektur Model

1. **Simple LSTM (`src/models/simple_lstm.py`):**
   - `Input(shape=(14, d))` → `LSTM(units, return_sequences=False)` → `Dropout(dropout)` → `Dense(1)`
   - Optimizer: `Adam(learning_rate)`, Loss: `MSE`, Metric: `MAE`, `EarlyStopping(monitor="val_loss", patience=12, min_delta=0.0001, restore_best_weights=True)`, `shuffle=False`.
2. **Stacked LSTM (`src/models/stacked_lstm.py`):**
   - `Input(shape=(14, d))` → 2–3 lapisan `LSTM` bertumpuk (`return_sequences=True` pada lapisan menengah, `return_sequences=False` pada lapisan terakhir, masing-masing diikuti `Dropout(dropout)`) → `Dense(1)`
   - Optimizer, loss, dan mekanisme `EarlyStopping` identik dengan Simple LSTM.
3. **Random Forest Regressor (`src/models/random_forest.py`):**
   - `sklearn.ensemble.RandomForestRegressor(n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, random_state=42, n_jobs=-1)`.

---

## 3.7 Skenario Eksperimen

Enam skenario eksperimen dijalankan secara konsisten untuk kedua horizon (**Daily** dan **Weekly**, total 12 model terlatih) dengan `random_seed = 42`:

| Skenario | Model | Feature Extraction |
|---:|---|---|
| 1 | Simple LSTM | Tanpa PCA |
| 2 | Stacked LSTM | Tanpa PCA |
| 3 | Simple LSTM | Dengan PCA |
| 4 | Stacked LSTM | Dengan PCA |
| 5 | Random Forest Regression | Tanpa PCA |
| 6 | Random Forest Regression | Dengan PCA |

---

## 3.8 Hyperparameter Tuning

*Hyperparameter tuning* terdefinisi secara eksplisit pada `configs/experiments.yaml` berupa daftar kandidat terkurasi (*predefined curated candidate list*) dengan total **96 tuning trials** di seluruh 12 kombinasi skenario–horizon:
- **Simple LSTM:** 6 kandidat × 2 varian PCA × 2 horizon = **24 trials** (`units ∈ {32, 64}`, `dropout ∈ {0.1, 0.2}`, `learning_rate ∈ {0.001, 0.003}`, `batch_size ∈ {16, 32}`, `epochs = 80`).
- **Stacked LSTM:** 6 kandidat × 2 varian PCA × 2 horizon = **24 trials** (`units ∈ {[32, 16], [64, 32], [32, 32, 16]}`, `dropout ∈ {0.1, 0.2, 0.3}`, `learning_rate ∈ {0.001, 0.003}`, `batch_size ∈ {16, 32}`, `epochs = 80`).
- **Random Forest Regressor:** 12 kandidat × 2 varian PCA × 2 horizon = **48 trials** (`n_estimators ∈ {100, 200, 300}`, `max_depth ∈ {6, 10, 15, None}`, `min_samples_split ∈ {2, 5, 10}`, `min_samples_leaf ∈ {1, 2, 4}`, `max_features ∈ {"sqrt", 0.7, 1.0}`).

Fungsi `tune_scenario_hyperparameters()` **tidak menerima data testing** (`X_test`, `y_test`) sama sekali. Konfigurasi terbaik dipilih murni berdasarkan **Validation RMSE terendah** pada skala asli `cnt`.

---

## 3.9 Metode Evaluasi

Setiap dari 12 kombinasi skenario–horizon dievaluasi pada data testing terisolasi dalam skala asli `cnt` menggunakan enam metrik wajib modul UAS (plus sMAPE sebagai pendamping):
1. **MSE** (*Mean Squared Error*)
2. **RMSE** (*Root Mean Squared Error*)
3. **MAE** (*Mean Absolute Error*)
4. **MAPE** (*Mean Absolute Percentage Error*) dan **sMAPE**
5. **Training Time** (detik, CPU)
6. **Testing / Inference Time** (detik, CPU)

Pemilihan **model terbaik** untuk rekomendasi sistem dan *default inference* (`src.api.get_best_model()`) dilakukan secara terpisah untuk Daily dan Weekly menggunakan **Validation RMSE terendah (`selection_split="val"`)** agar data uji tetap bersih sebagai alat ukur generalisasi akhir.
