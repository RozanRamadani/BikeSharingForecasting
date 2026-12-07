# Preprocessing, Feature Engineering & PCA Documentation

> **Status:** Implemented and Verified (Milestone 3)  
> **Summary Artifact:** [`reports/preprocessing_summary.json`](../reports/preprocessing_summary.json)

---

## 1. Chronological Data Splitting (`day.csv`, 731 Rows)

All splitting occurs **strictly chronologically before any statistic-learning preprocessing** (`SimpleImputer`, `OneHotEncoder`, `MinMaxScaler`, `PCA`):

| Split | Row Indices (Inclusive) | Row Count | Date Range | Role |
|---|---|---|---|---|
| **Outer Train (80%)** | `0 .. 583` | `584` | `2011-01-01` to `2012-08-06` | Training + Chronological Validation |
| **Inner Train (80% of Train)** | `0 .. 466` | `467` | `2011-01-01` to `2012-04-11` | **Exclusive fit split** for imputers, encoders, scaler, PCA, and model fitting |
| **Validation (20% of Train)** | `467 .. 583` | `117` | `2012-04-12` to `2012-08-06` | Early stopping / hyperparameter validation |
| **Test (20%)** | `584 .. 730` | `147` | `2012-08-07` to `2012-12-31` | Strictly isolated held-out evaluation |

- Historical rows immediately preceding `val_start_idx` (`467`) and `test_start_idx` (`584`) are retained as **read-only lookback context** (`[t - 13 .. t]`) so the very first validation (`2012-04-12`) and test (`2012-08-07`) target windows can be constructed without losing test samples or leaking future targets.
- Target windows for Inner Train never cross into Validation (`<= 2012-04-11`), and target windows for Validation never cross into Test (`<= 2012-08-06`).

---

## 2. Feature Inventory & Future Weather Causality

### Excluded Columns (Strictly Dropped Before Feature Construction)
- `instant` (`identifier`)
- `casual` (`leakage` — forms `cnt`)
- `registered` (`leakage` — forms `cnt`)
- `dteday` (`temporal_index` — not passed as a raw string predictor)
- **Target-day actual weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit` at `t+1..t+7`)** — excluded because future actual weather is unavailable at forecast origin `t`.

### Predictor Features Available at Forecast Origin `t` (`24` Engineered → `29` Encoded)

1. **Calendar at origin `t`:** `yr`, `holiday`, `workingday`, `season` (one-hot: 4 cols), `weathersit` (one-hot: 3 cols observed in train `1, 2, 3`).
2. **Cyclical encodings at origin `t`:** `mnth_sin`, `mnth_cos`, `weekday_sin`, `weekday_cos`.
3. **Deterministic known-in-advance calendar for `t+1` (derived solely from `dteday[t] + 1 day`):** `next_day_mnth_sin`, `next_day_mnth_cos`, `next_day_weekday_sin`, `next_day_weekday_cos`, `next_day_is_weekend`.
4. **Historical weather observed at origin `t` (`<= t`):** `temp`, `atemp`, `hum` (with `hum == 0.0` on `2011-03-10` masked to `NaN` and imputed via Inner-Train median `0.634167`), `windspeed`.
5. **Causal target history (`<= t`):** `cnt_origin` (`cnt[t]`), `cnt_lag_1`, `cnt_lag_7`, `cnt_lag_14`, `cnt_rolling_mean_7`, `cnt_rolling_mean_14`.

> **Operational Forecasting Note:** The pipeline (`build_causal_features`) includes an optional `weather_forecast` hook (`forecast_temp`, `forecast_hum`, `forecast_windspeed`, `forecast_weathersit`) for future application integration. All offline benchmark experiments (Scenarios 1–6) run with `weather_forecast=None` and do **not** claim operational forecasting using unseen future weather observations.

---

## 3. Target Formulations (Daily & Weekly)

- **Daily Forecasting (`horizon="daily"`):**
  $$y_{\text{daily}}(t) = \text{cnt}[t + 1]$$
  - Train: `439` samples (`2011-01-29` .. `2012-04-11`)
  - Validation: `117` samples (`2012-04-12` .. `2012-08-06`)
  - Test: `147` samples (`2012-08-07` .. `2012-12-31`)

- **Weekly Forecasting (`horizon="weekly"`):**
  $$y_{\text{weekly}}(t) = \sum_{k=1}^{7} \text{cnt}[t + k]$$
  *(Cumulative 7-day total, not a 7-day average.)*
  - Train: `433` samples (`2011-01-29..2011-02-04` through `2012-04-05..2012-04-11`)
  - Validation: `111` samples (`2012-04-12..2012-04-18` through `2012-07-31..2012-08-06`)
  - Test: `141` samples (`2012-08-07..2012-08-13` through `2012-12-25..2012-12-31`)

---

## 4. Scaling & PCA Details (Fitted Exclusively on Inner Train Rows `14..466`)

- **Normalization (UAS Module Requirement):** `MinMaxScaler(feature_range=(0.0, 1.0))` applied to all `29` imputed & encoded predictor columns (fitted strictly on Inner Train; never applied to target `cnt` inside `FeaturePreprocessor`).
- **PCA Configuration:** `PCA(n_components=0.95, svd_solver="full", random_state=42)` enabled for Scenarios **3, 4, and 6** only (applied right after `MinMaxScaler`, never applied to `cnt`).
- **Components Retained:** **`11`** components (reduced from `29` encoded features), capturing **`95.72%` (`0.957204`)** cumulative explained variance.
- **Per-Component Explained Variance Ratios:**
  `[0.2186, 0.1586, 0.1432, 0.1358, 0.1022, 0.0741, 0.0612, 0.0230, 0.0167, 0.0127, 0.0109]`
- **Persisted Preprocessor Artifacts (`data/processed/preprocessors/`):**
  - `preprocessor_daily_no_pca.joblib`
  - `preprocessor_daily_pca.joblib`
  - `preprocessor_weekly_no_pca.joblib`
  - `preprocessor_weekly_pca.joblib`

---

## 5. Fair Input & Target Shapes Across All 6 Scenarios

Lookback window size: `L = 14` days (`[t - 13 .. t]`).

| Scenario | Model | PCA | Daily Shapes (`Train / Val / Test`) | Weekly Shapes (`Train / Val / Test`) |
|---|---|---|---|---|
| 1 | Simple LSTM | No | `(439, 14, 29) / (117, 14, 29) / (147, 14, 29)` | `(433, 14, 29) / (111, 14, 29) / (141, 14, 29)` |
| 2 | Stacked LSTM | No | `(439, 14, 29) / (117, 14, 29) / (147, 14, 29)` | `(433, 14, 29) / (111, 14, 29) / (141, 14, 29)` |
| 3 | Simple LSTM | Yes | `(439, 14, 11) / (117, 14, 11) / (147, 14, 11)` | `(433, 14, 11) / (111, 14, 11) / (141, 14, 11)` |
| 4 | Stacked LSTM | Yes | `(439, 14, 11) / (117, 14, 11) / (147, 14, 11)` | `(433, 14, 11) / (111, 14, 11) / (141, 14, 11)` |
| 5 | Random Forest | No | `(439, 29) / (117, 29) / (147, 29)` | `(433, 29) / (111, 29) / (141, 29)` |
| 6 | Random Forest | Yes | `(439, 11) / (117, 11) / (147, 11)` | `(433, 11) / (111, 11) / (141, 11)` |
