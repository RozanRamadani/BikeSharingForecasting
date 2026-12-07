# Modeling, Tuning & 6-Scenario Evaluation Documentation

> **Status:** Implemented, Tuned, Evaluated, and Persisted (Finalized with **MinMaxScaler** per UAS Module)  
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
  - **Simple LSTM & Stacked LSTM:** Uses `TargetScaler` (`MinMaxScaler(feature_range=(0.0, 1.0), clip=False)` fitted **exclusively on `y_train`**, applied to `y_train` and `y_val`, never `y_test`). All predictions are inverse-transformed back to the original `cnt` scale before computing MSE, RMSE, MAE, MAPE, and sMAPE.
  - **Random Forest Regressor:** Uses original unscaled `cnt` targets directly (scale-invariant tree splits).
- **Fair Representation Disclosure:**
  - All 6 scenarios share the exact same dataset (`day.csv`), chronological split (`467 / 117 / 147`), causal feature engineering rules, and identical Daily (`439 / 117 / 147`) & Weekly (`433 / 111 / 141`) target indices.
  - However, **LSTM models consume 14-day 3D sequences `(14, d)`** while **Random Forest consumes 2D tabular engineered features `(d)` at forecast origin `t`** (which already incorporate causal lags `0, 1, 7, 14` and rolling means `7, 14`). Because input tensor representations differ structurally, comparisons reflect model-and-representation performance rather than identical tensor inputs.

---

## 3. Controlled Hyperparameter Tuning (`configs/experiments.yaml`)

All hyperparameter selection was performed **strictly on Validation RMSE** (original `cnt` scale) with `random_seed=42` on CPU (`TensorFlow 2.21.0`, `scikit-learn 1.9.1`). Test data was never accessed during tuning.

### Search Spaces (Predefined Curated Candidate Lists)
Rather than an exhaustive Cartesian grid search (`16 / 36 / 324` combinations), each scenario–horizon run evaluated a **predefined curated list of candidate configurations** defined explicitly in `configs/experiments.yaml` (identical across Daily and Weekly horizons, and across both No-PCA and PCA variants) to keep CPU-only tuning tractable (`24 + 24 + 48 = 96` total tuning trials across all `12` runs). Full audit details are documented in [`docs/MILESTONE_4_AUDIT.md`](MILESTONE_4_AUDIT.md):
- **Simple LSTM (`6` predefined candidates per scenario per horizon; `24` trials total across Scenarios 1 & 3 × Daily & Weekly):** sampled across `units in {32, 64}`, `dropout in {0.1, 0.2}`, `learning_rate in {0.001, 0.003}`, `batch_size in {16, 32}`, `epochs=80` (with EarlyStopping).
- **Stacked LSTM (`6` predefined candidates per scenario per horizon; `24` trials total across Scenarios 2 & 4 × Daily & Weekly):** sampled across `units in {[32, 16], [64, 32], [32, 32, 16]}`, `dropout in {0.1, 0.2, 0.3}`, `learning_rate in {0.001, 0.003}`, `batch_size in {16, 32}`, `epochs=80` (with EarlyStopping).
- **Random Forest (`12` predefined candidates per scenario per horizon; `48` trials total across Scenarios 5 & 6 × Daily & Weekly):** sampled across `n_estimators in {100, 200, 300}`, `max_depth in {6, 10, 15, None}`, `min_samples_split in {2, 5, 10}`, `min_samples_leaf in {1, 2, 4}`, `max_features in {"sqrt", 0.7, 1.0}`.

---

## 4. Actual Evaluation Results (`MinMaxScaler`, 12 Model–Horizon Combinations)

### 4.1 Daily Forecasting (`cnt[t + 1]`, Test `n = 147`)

| Scen. | Model | PCA | Best Hyperparameters | Train RMSE | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train (s) | Infer (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Simple LSTM** | **No** | `units=64, drop=0.2, lr=0.001, bs=16 (best_ep=46)` | 740.91 | **1044.01** | **1,620,964.49** | **1273.17** | **951.62** | 211.75% | **20.13%** | 15.20 | 0.0948 |
| 2 | Stacked LSTM | No | `units=[64,32], drop=0.2, lr=0.001, bs=32 (best_ep=26)` | 797.85 | 1076.94 | 2,224,116.84 | 1491.35 | 1177.33 | 219.05% | 24.11% | 11.86 | 0.0968 |
| 3 | Simple LSTM | Yes | `units=64, drop=0.2, lr=0.003, bs=32 (best_ep=22)` | 718.21 | 1060.38 | 1,825,749.23 | 1351.20 | 1043.68 | 221.62% | 21.67% | 6.83 | 0.0942 |
| 4 | Stacked LSTM | Yes | `units=[64,32], drop=0.3, lr=0.003, bs=16 (best_ep=15)` | 801.43 | 1080.50 | 2,081,046.64 | 1442.58 | 1121.67 | 221.26% | 23.10% | 11.96 | 0.0903 |
| 5 | Random Forest | No | `n_est=200, depth=None, split=10, leaf=4, feat=sqrt` | 568.88 | 1421.77 | 2,708,975.85 | 1645.90 | 1424.89 | **190.62%** | 28.38% | 0.25 | 0.0494 |
| 6 | Random Forest | Yes | `n_est=200, depth=6, split=5, leaf=2, feat=1.0` | 577.31 | 1146.72 | 2,664,028.44 | 1632.19 | 1287.57 | 207.62% | 25.45% | 0.27 | **0.0467** |

### 4.2 Weekly Forecasting (`sum(cnt[t + 1 : t + 8])`, Test `n = 141`)

| Scen. | Model | PCA | Best Hyperparameters | Train RMSE | Val RMSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test sMAPE | Train (s) | Infer (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Simple LSTM | No | `units=64, drop=0.2, lr=0.003, bs=32 (best_ep=21)` | 3261.68 | 3419.68 | **51,066,101.92** | **7146.05** | **5251.50** | **18.91%** | **14.83%** | 7.59 | 0.0889 |
| 2 | Stacked LSTM | No | `units=[64,32], drop=0.3, lr=0.003, bs=16 (best_ep=2)` | 8472.60 | 3265.14 | 104,372,157.85 | 10216.27 | 8678.24 | 23.84% | 25.88% | 7.57 | 0.0997 |
| **3** | **Simple LSTM** | **Yes** | `units=64, drop=0.1, lr=0.001, bs=32 (best_ep=16)` | 2839.81 | **3253.41** | 54,309,020.90 | 7369.47 | 5782.44 | 19.73% | 16.16% | 6.59 | 0.0986 |
| 4 | Stacked LSTM | Yes | `units=[64,32], drop=0.3, lr=0.003, bs=16 (best_ep=5)` | 6091.05 | 3295.73 | 56,250,182.45 | 7500.01 | 6201.83 | 19.98% | 17.29% | 8.48 | 0.1112 |
| 5 | Random Forest | No | `n_est=100, depth=10, split=5, leaf=2, feat=0.7` | 1234.75 | 7694.24 | 129,839,147.29 | 11394.70 | 10140.71 | 26.84% | 27.19% | 0.15 | **0.0322** |
| 6 | Random Forest | Yes | `n_est=100, depth=6, split=2, leaf=1, feat=1.0` | 2079.92 | 5082.24 | 107,552,904.27 | 10370.77 | 8727.36 | 26.02% | 22.98% | **0.14** | 0.0364 |

---

## 5. Key Analytical Findings

1. **Best Models (Unbiased Validation Selection vs. Retrospective Test Evaluation):**
   - **Unbiased Validation Selection (`argmin val_rmse`, default in `get_best_model`):**
     - **Daily:** **Scenario 1 (Simple LSTM, No PCA)** (`Val RMSE = 1044.01`, `Test RMSE = 1273.17`, `Test MAE = 951.62`, `Test sMAPE = 20.13%`).
     - **Weekly:** **Scenario 3 (Simple LSTM + PCA)** (`Val RMSE = 3253.41`, `Test RMSE = 7369.47`, `Test MAE = 5782.44`, `Test MAPE = 19.73%`, `Test sMAPE = 16.16%`).
   - **Retrospective Test Evaluation (`argmin test_rmse`, post-hoc comparison only):**
     - **Daily:** **Scenario 1 (Simple LSTM, No PCA)** (`Test RMSE = 1273.17`).
     - **Weekly:** **Scenario 1 (Simple LSTM, No PCA)** (`Test RMSE = 7146.05`, `Test MAE = 5251.50`, `Test MAPE = 18.91%`, `Test sMAPE = 14.83%`).
2. **Impact of PCA vs. Non-PCA (`29` → `11` PCs, `95.72%` variance):**
   - PCA consistently improved **Stacked LSTM** (`-48.76` Daily RMSE; `-2716.26` Weekly RMSE) and **Random Forest** (`-13.71` Daily RMSE; `-1023.93` Weekly RMSE) on both horizons by removing strong collinearity (`temp`/`atemp`, cyclical/calendar terms).
   - On **Simple LSTM**, Non-PCA achieved slightly lower Test RMSE on both horizons, while **Simple LSTM + PCA** achieved the lowest Weekly Validation RMSE (`3253.41`) and cut Daily training time by more than half (`15.20s` → `6.83s`).
3. **Overfitting & Distribution Shift:**
   - Random Forest exhibits large generalization gaps (`Test/Train RMSE` ratio `2.83–2.89` Daily; `4.99–9.23` Weekly) because the 2012 test period has a much higher mean `cnt` than Inner Train (`2011-01..2012-04`) and tree ensembles cannot extrapolate beyond observed training leaves.
   - LSTM models under `MinMaxScaler` generalize substantially better (`1.72–1.88` Daily; `1.21–2.60` Weekly), controlled by `Dropout` and `EarlyStopping` on `val_loss`.
4. **Daily MAPE Spike Explanation:**
   - Daily Test MAPE (`190.62%–221.62%`) is heavily inflated by extreme low-demand storm day `2012-10-29` (`cnt = 22`, Hurricane Sandy), retained per anti-cherry-picking rules. Daily sMAPE (`20.13%–28.38%`) and Weekly MAPE (`18.91%–26.84%`) provide stable complementary percentage error views.
