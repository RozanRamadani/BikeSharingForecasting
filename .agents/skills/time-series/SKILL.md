---
name: time-series
description: Chronological splitting, sliding window construction, daily/weekly forecasting horizons, temporal leakage prevention, and time-series validation.
---

# Time-Series Forecasting & Leakage Prevention

Apply these rules to all data preparation, feature engineering, windowing, and validation code for the UCI Bike Sharing dataset.

## 1. Chronological Splitting (80% / 20%)

1. Parse timestamps (`dteday`, plus `hr` if using hourly granularity) and sort records in strictly ascending chronological order before any split.
2. Verify monotonicity (`index.is_monotonic_increasing`) and check for duplicate or missing timestamps.
3. Compute the split boundary using index slicing (`split_idx = int(len(df) * 0.80)`):
   - **Training set:** `df.iloc[:split_idx]` (earliest 80%).
   - **Testing set:** `df.iloc[split_idx:]` (latest 20%).
4. **Never** use `train_test_split(..., shuffle=True)` or random K-Fold cross-validation.

## 2. Leakage Prevention Rules

- **Drop target components immediately:** Remove `casual` and `registered` before feature selection, scaling, or PCA. Only `cnt` is the target (`cnt = casual + registered`).
- **Train-only fitting:** Fit scalers (`StandardScaler`, `MinMaxScaler`), encoders, imputers, and `PCA` strictly on the training split (`fit_transform(X_train)`), then apply `.transform(X_val)` and `.transform(X_test)`.
- **Strict temporal causality:** Every feature used to predict at forecast origin `t` must depend solely on timestamps `<= t` (or known deterministic calendar attributes like month/weekday/holiday if strictly pre-known and verified). Never compute global min/max, global mean imputation, or centered rolling windows across the full dataset.
- **No boundary crossing:** When constructing lag features or sliding windows for the test split, ensure test targets never leak into training windows and training fit statistics never incorporate test targets.

## 3. Sliding Window Construction

Define lookback window length `L` (timesteps) and forecast horizon `H` explicitly in configuration:

- **Input window at origin `t`:** observations `[t - L + 1, ..., t]`.
- **For LSTM models (Simple LSTM & Stacked LSTM):**
  - Shape inputs as 3D tensors: `(n_samples, L, n_features)`.
  - If PCA is enabled (Scenarios 3 & 4), fit PCA on flattened or per-timestep training features (using only training records), transform features to `n_components` first, and then build `(n_samples, L, n_components)` sequences.
- **For Random Forest Regressor (Scenarios 5 & 6):**
  - Convert each lookback window (or explicit causal lag/rolling feature vector) into a 2D tabular matrix `(n_samples, n_flat_features)`.
  - If PCA is enabled (Scenario 6), fit PCA strictly on the 2D training matrix after scaling, and transform train/test identically.

## 4. Forecasting Horizons (Daily & Weekly)

All 6 scenarios must support both prediction horizons cleanly:

1. **Daily Forecasting (1-day ahead):**
   - Predict `cnt` for day `t + 1` given history up to `t`.
   - If the pipeline uses `day.csv`, the target is `cnt[t + 1]`. If `hour.csv` is aggregated to daily totals first, document the exact aggregation rule (`sum` of hourly `cnt` per `dteday`).
2. **Weekly Forecasting (7-day total):**
   - Predict the **total** rental count across the next 7 consecutive days:
     $$\text{target}_{\text{weekly}}(t) = \sum_{k=1}^{7} \text{cnt}_{t+k}$$
   - Construct weekly targets carefully without overlapping test targets into training samples (drop any training sample whose 7-day target window reaches `>= split_idx`).

## 5. Time-Series Validation (Inside Training Split Only)

- For hyperparameter tuning or early stopping, carve validation data chronologically from the **tail of the 80% training split** (e.g., first 80% of train -> inner train, last 20% of train -> validation) or use `TimeSeriesSplit` / expanding-window walk-forward validation **strictly within the 80% training set**.
- Never touch the 20% test set during model selection, early stopping, or PCA component selection.
