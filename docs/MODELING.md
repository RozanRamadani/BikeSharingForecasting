# Modeling, Tuning & 6-Scenario Evaluation Documentation

> **Status:** Implemented, Tuned, Evaluated, and Persisted (Milestone 4)  
> **Academic Note:** The 6-scenario combination below remains the group's **initial proposed design** and requires **administrative confirmation from the course lecturer/coordinator**.

---

## 1. Implemented Model Architectures

1. **Simple LSTM (`src/models/simple_lstm.py`):**
   - `Input(shape=(14, d))` → `LSTM(units, return_sequences=False)` → `Dropout(rate)` → `Dense(1)`
   - Optimizer: `Adam(learning_rate)`, Loss: `MSE`, Metric: `MAE`, `EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)`.
2. **Stacked LSTM (`src/models/stacked_lstm.py`):**
   - `Input(shape=(14, d))` → 2–3 stacked `LSTM` layers (`return_sequences=True` on intermediate layers, `return_sequences=False` on the final LSTM layer, each followed by `Dropout(rate)`) → `Dense(1)`
   - Optimizer: `Adam(learning_rate)`, Loss: `MSE`, Metric: `MAE`, `EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)`.
3. **Random Forest Regressor (`src/models/random_forest.py`):**
   - `sklearn.ensemble.RandomForestRegressor` operating on 2D origin-`t` tabular features (`n_jobs=-1`, `random_state=42`).

## 2. Target Scaling & Fair Evaluation Design

- **Target Scaling Decision:**
  - **Simple LSTM & Stacked LSTM:** Uses `TargetScaler` (`StandardScaler` fitted **exclusively on `y_train`**, applied to `y_train` and `y_val`, never `y_test`). All predictions are inverse-transformed back to the original `cnt` scale before computing MSE, RMSE, MAE, MAPE, and sMAPE.
  - **Random Forest Regressor:** Uses original unscaled `cnt` targets directly (scale-invariant tree splits).
- **Fair Representation Disclosure:**
  - All 6 scenarios share the exact same dataset (`day.csv`), chronological split (`467 / 117 / 147`), causal feature engineering rules, and identical Daily (`439 / 117 / 147`) & Weekly (`433 / 111 / 141`) target indices.
  - However, **LSTM models consume 14-day 3D sequences `(14, d)`** while **Random Forest consumes 2D tabular engineered features `(d)` at forecast origin `t`** (which already incorporate causal lags `0, 1, 7, 14` and rolling means `7, 14`). Because input tensor representations differ structurally, comparisons reflect model-and-representation performance rather than identical tensor inputs.

---

## 3. Controlled Hyperparameter Tuning (`configs/experiments.yaml`)

All hyperparameter selection was performed **strictly on Validation RMSE** (original `cnt` scale) with `random_seed=42` on CPU (`Intel Core i5-1235U`, TensorFlow CPU `2.18.1`). Test data was never accessed during tuning.

### Search Spaces (Predefined Curated Candidate Lists)
Rather than an exhaustive Cartesian grid search (`16 / 36 / 324` combinations), each scenario–horizon run evaluated a **predefined curated list of candidate configurations** defined explicitly in `configs/experiments.yaml` (identical across Daily and Weekly horizons, and across both No-PCA and PCA variants) to keep CPU-only tuning tractable (`24 + 24 + 48 = 96` total tuning trials across all `12` runs). Full audit details are documented in [`docs/MILESTONE_4_AUDIT.md`](MILESTONE_4_AUDIT.md):
- **Simple LSTM (`6` predefined candidates per scenario per horizon; `24` trials total across Scenarios 1 & 3 × Daily & Weekly):** sampled across `units in {32, 64}`, `dropout in {0.1, 0.2}`, `learning_rate in {0.001, 0.003}`, `batch_size in {16, 32}`, `epochs=80` (with EarlyStopping).
- **Stacked LSTM (`6` predefined candidates per scenario per horizon; `24` trials total across Scenarios 2 & 4 × Daily & Weekly):** sampled across `units in {[32, 16], [64, 32], [32, 32, 16]}`, `dropout in {0.1, 0.2, 0.3}`, `learning_rate in {0.001, 0.003}`, `batch_size in {16, 32}`, `epochs=80` (with EarlyStopping).
- **Random Forest (`12` predefined candidates per scenario per horizon; `48` trials total across Scenarios 5 & 6 × Daily & Weekly):** sampled across `n_estimators in {100, 200, 300}`, `max_depth in {6, 10, 15, None}`, `min_samples_split in {2, 5, 10}`, `min_samples_leaf in {1, 2, 4}`, `max_features in {"sqrt", 0.7, 1.0}`.

---

## 4. Actual Evaluation Results (12 Model–Horizon Combinations)

### 4.1 Daily Forecasting (`cnt[t + 1]`, Test `n = 147`)

| Scen. | Model | PCA | Best Hyperparameters | Train RMSE | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train (s) | Infer (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Simple LSTM | No | `units=64, drop=0.2, lr=0.001, bs=16 (best_ep=2)` | 866.38 | 1150.84 | 2,207,307.84 | 1485.70 | 1201.47 | 210.10% | 24.37% | 3.72 | 0.0681 |
| 2 | Stacked LSTM | No | `units=[64,32], drop=0.2, lr=0.001, bs=16 (best_ep=20)` | 751.19 | 1132.15 | 2,377,015.19 | 1541.76 | 1217.68 | 219.24% | 24.74% | 11.52 | 0.0710 |
| **3** | **Simple LSTM** | **Yes** | `units=64, drop=0.2, lr=0.003, bs=32 (best_ep=14)` | 659.48 | 1109.50 | **2,158,678.61** | **1469.24** | 1219.08 | 183.75% | 24.87% | 4.90 | 0.0696 |
| 4 | Stacked LSTM | Yes | `units=[64,32], drop=0.2, lr=0.001, bs=16 (best_ep=33)` | 670.51 | 1096.25 | 2,217,353.57 | 1489.08 | **1199.15** | 207.46% | 24.70% | 14.62 | 0.1006 |
| 5 | Random Forest | No | `n_est=200, depth=None, split=10, leaf=4, feat=sqrt` | 568.82 | 1421.76 | 2,708,775.83 | 1645.84 | 1424.83 | 190.62% | 28.38% | 0.25 | 0.0645 |
| 6 | Random Forest | Yes | `n_est=100, depth=10, split=5, leaf=2, feat=0.7` | 420.60 | 1497.03 | 3,372,802.36 | 1836.52 | 1592.88 | 182.52% | 31.53% | 0.12 | 0.0308 |

### 4.2 Weekly Forecasting (`sum(cnt[t + 1 : t + 8])`, Test `n = 141`)

| Scen. | Model | PCA | Best Hyperparameters | Train RMSE | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train (s) | Infer (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Simple LSTM** | **No** | `units=64, drop=0.2, lr=0.003, bs=32 (best_ep=14)` | 2693.15 | 4609.02 | **67,752,421.23** | **8231.19** | **6700.70** | **22.00%** | **18.14%** | 4.96 | 0.0690 |
| 2 | Stacked LSTM | No | `units=[64,32], drop=0.2, lr=0.001, bs=32 (best_ep=11)` | 2310.09 | 4406.11 | 77,740,358.05 | 8817.05 | 7392.99 | 23.42% | 19.84% | 8.20 | 0.0817 |
| 3 | Simple LSTM | Yes | `units=64, drop=0.2, lr=0.003, bs=32 (best_ep=41)` | 1687.37 | 4942.41 | 85,856,191.45 | 9265.86 | 8035.14 | 24.48% | 21.53% | 10.91 | 0.1118 |
| 4 | Stacked LSTM | Yes | `units=[64,32], drop=0.2, lr=0.001, bs=16 (best_ep=10)` | 2838.35 | 4753.54 | 79,115,871.23 | 8894.71 | 7510.41 | 23.71% | 20.07% | 11.93 | 0.0924 |
| 5 | Random Forest | No | `n_est=100, depth=10, split=5, leaf=2, feat=0.7` | 1234.97 | 7694.40 | 129,836,165.50 | 11394.57 | 10140.37 | 26.84% | 27.19% | 0.21 | 0.0632 |
| 6 | Random Forest | Yes | `n_est=100, depth=6, split=2, leaf=1, feat=1.0` | 2037.83 | 7956.65 | 125,884,098.44 | 11219.81 | 9876.35 | 26.16% | 26.53% | 0.13 | 0.0409 |

---

## 5. Key Analytical Findings

1. **Best Models (Unbiased Validation Selection vs. Retrospective Test Evaluation):**
   - **Unbiased Validation Selection (`argmin val_rmse`, default in `get_best_model`):**
     - **Daily:** **Scenario 4 (Stacked LSTM + PCA)** (`Val RMSE = 1096.25`, `Test RMSE = 1489.08`, `Test MAE = 1199.15`).
     - **Weekly:** **Scenario 2 (Stacked LSTM, No PCA)** (`Val RMSE = 4406.11`, `Test RMSE = 8817.05`, `Test MAE = 7392.99`).
   - **Retrospective Test Evaluation (`argmin test_rmse`, post-hoc comparison only):**
     - **Daily:** **Scenario 3 (Simple LSTM + PCA)** achieved the lowest Test RMSE (`1469.24`, `Val RMSE = 1109.50`), closely followed by Scenario 1 (`1485.70`) and Scenario 4 (`1489.08`).
     - **Weekly:** **Scenario 1 (Simple LSTM, No PCA)** achieved the lowest Test RMSE (`8231.19`, `Val RMSE = 4609.02`, `MAE = 6700.70`, `MAPE = 22.00%`, `sMAPE = 18.14%`).
2. **Impact of PCA vs. Non-PCA:**
   - On **Daily**, PCA slightly improved both LSTM models (Simple LSTM `-16.46` RMSE; Stacked LSTM `-52.68` RMSE) by compressing collinear features (`temp`/`atemp`, cyclical/calendar terms) from `29` to `13` dimensions, but degraded Random Forest (`+190.68` RMSE) because tree splits lose sharp axis-aligned thresholds on raw lag features (`cnt_origin`, `cnt_rolling_mean_7`).
   - On **Weekly**, Non-PCA outperformed PCA for both Simple LSTM (`8231.19` vs `9265.86`) and Stacked LSTM (`8817.05` vs `8894.71`), whereas Random Forest with PCA was marginally better (`-174.76` RMSE) while still trailing LSTMs substantially due to tree extrapolation limits.
3. **Overfitting & Distribution Shift:**
   - Random Forest exhibits severe generalization gaps (`Test/Train RMSE` ratio `2.89–4.37` Daily; `5.51–9.23` Weekly) because the 2012 test period has a much higher mean `cnt` than Inner Train (`2011-01..2012-04`) and tree ensembles cannot extrapolate beyond observed training target leaves.
   - LSTM models show moderate gaps (`1.71–2.23` Daily; `3.06–5.49` Weekly), controlled by `Dropout` and `EarlyStopping` on `val_loss`.
4. **Daily MAPE Spike Explanation:**
   - Daily Test MAPE (`182.52%–219.24%`) is heavily inflated by extreme low-demand storm day `2012-10-29` (`cnt = 22`, Hurricane Sandy), which remains retained in test evaluation per anti-cherry-picking rules. Daily sMAPE (`24.37%–31.53%`) and Weekly MAPE (`22.00%–27.19%`) provide stable complementary percentage error views.
