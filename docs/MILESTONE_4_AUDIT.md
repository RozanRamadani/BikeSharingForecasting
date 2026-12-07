# Milestone 4 — Post-Experiment Forensic Audit Report

> **Verdict:** **VALID (No Retraining Required)**  
> Zero numerical, alignment, data-leakage, or persistence defects were found in the executed Milestone 4 experiments (`12/12` scenario–horizon runs). Two transparency/methodology clarifications (predefined tuning search wording and validation-based vs. retrospective test-based best-model selection) are documented and fixed in code/docs without altering valid experimental outputs.

---

## 1. Audit of Hyperparameter Search (`configs/experiments.yaml` & `tuning_summary.json`)

### Findings
1. **Actual Configurations Tested per Model:**
   - **Simple LSTM (Scenarios 1 & 3 — No-PCA & PCA):** `6` configurations per scenario per horizon × `2` PCA variants × `2` horizons = **`24` trials** (`12` per horizon)
   - **Stacked LSTM (Scenarios 2 & 4 — No-PCA & PCA):** `6` configurations per scenario per horizon × `2` PCA variants × `2` horizons = **`24` trials** (`12` per horizon)
   - **Random Forest Regressor (Scenarios 5 & 6 — No-PCA & PCA):** `12` configurations per scenario per horizon × `2` PCA variants × `2` horizons = **`48` trials** (`24` per horizon)
   - **Total Executed Trials:** `24 + 24 + 48 = 96` trials (`48` trials per horizon × `2` horizons across `12` scenario–horizon runs in `reports/metrics/tuning_summary.json` and `models/*/*/metadata.json`).
2. **Search Strategy (`Predefined Curated Candidates`, NOT Full Cartesian Grid):**
   - `configs/experiments.yaml` (`tuning_grids`) explicitly lists curated candidate dictionaries (`6 / 6 / 12`), **not** a Cartesian product (`itertools.product`), and **not** random search.
   - A full Cartesian product of the unique parameter values mentioned in `docs/MODELING.md` would have been `2 × 2 × 2 × 2 = 16` (Simple LSTM), `3 × 3 × 2 × 2 = 36` (Stacked LSTM), and `3 × 4 × 3 × 3 × 3 = 324` (Random Forest).
   - **Documentation Discrepancy Identified:** `docs/MODELING.md` previously summarized unique parameter sets alongside `(6 candidates)` / `(12 candidates)`, which could mislead readers into thinking a full Cartesian grid was evaluated. **Action taken:** Updated `docs/MODELING.md` to explicitly state *predefined curated candidate lists* and reference `configs/experiments.yaml`.
3. **Consistency Across Horizons:** Trial counts (`6, 6, 12`) are identical across Daily and Weekly horizons.
4. **Winner Selection Criterion:** Audited `src/pipelines/experiment_runner.py` (`tune_scenario_hyperparameters`) and verified across all `12/12` entries in `reports/metrics/tuning_summary.json` that `selected_matches_min_val == True` — every scenario selected strictly `argmin(val_rmse)` in original `cnt` scale.
5. **Test-Set Isolation During Tuning:**
   - Function signature `tune_scenario_hyperparameters(model_family, x_train, y_train, x_val, y_val, tuning_grid, early_stopping_cfg, random_seed)` does **not** accept `x_test` or `y_test`.
   - `EarlyStopping(monitor="val_loss")` monitors `y_val` only.
   - `TargetScaler` fits strictly on `y_train` inside `fit()`.

---

## 2. Audit of Metric Calculation, Target Scale & Index Alignment

Verified programmatically across all `12` bundles by cross-checking `models/*/actual_vs_predicted.json` against raw `data/raw/day.csv`, `metadata.json`, and `reports/metrics/experiment_results_{daily,weekly}.csv`:

- **Original `cnt` Scale:** Every LSTM prediction is inverse-transformed via `TargetScaler.inverse_transform()` before computing MSE, RMSE, MAE, MAPE, and sMAPE.
- **Exact Index & Date Alignment:**
  - **Daily (`n = 147`):** `target_start_date == target_end_date`, covering `2012-08-07` through `2012-12-31`, matching `cnt[t + 1]` in `day.csv` with `0` mismatches and `0` dropped test rows.
  - **Weekly (`n = 141`):** `target_end_date - target_start_date == 6 days` (7 inclusive calendar days), covering `2012-08-07..2012-08-13` through `2012-12-25..2012-12-31`, matching exact 7-day cumulative sum `sum(cnt[t + 1 : t + 8])` in `day.csv` with `0` mismatches and `0` dropped test rows.
- **Exact Metric Reproducibility:** Recomputing `MSE`, `RMSE`, `MAE`, `MAPE`, and `sMAPE` via `compute_regression_metrics()` from `actual_vs_predicted.json` matches both `metadata.json` and CSV exports within `rtol = 1e-12` across all 12 runs.

### Manual Sample Calculation Verification

#### A. Daily Scenario 3 (Simple LSTM + PCA, `n = 147`)
| Sample `idx` | Origin | Target Date | Actual (`y`) | Predicted (`y_hat`) | Error (`y - y_hat`) | Squared Error | APE (`%`) | sAPE (`%`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| `0` | `2012-08-06` | `2012-08-07` | `7273.0` | `6164.03` | `+1108.97` | `1,229,817.60` | `15.25%` | `16.51%` |
| `1` | `2012-08-07` | `2012-08-08` | `7534.0` | `6191.42` | `+1342.58` | `1,802,527.04` | `17.82%` | `19.56%` |
| `2` | `2012-08-08` | `2012-08-09` | `7286.0` | `6191.70` | `+1094.30` | `1,197,489.31` | `15.02%` | `16.24%` |
| `83` | `2012-10-28` | `2012-10-29` *(Hurricane Sandy)* | `22.0` | `4907.68` | `-4885.68` | `23,869,884.05` | `22207.64%` | `198.21%` |

- **Low-Target MAPE Sensitivity Check (Diagnostic Only, No Data Removed):** Single observation `idx=83` (`2012-10-29`, `cnt=22`) contributes `22,207.64 / 147 = 151.07` percentage points to Daily S3 MAPE (`183.75%`). Excluding that single storm day purely as a diagnostic check yields `MAPE = 32.90%`, `sMAPE = 23.68%`, `RMSE = 1417.73`. Retaining `2012-10-29` confirms full compliance with anti-cherry-picking governance.

#### B. Weekly Scenario 1 (Simple LSTM, No PCA, `n = 141`)
| Sample `idx` | Origin | Target 7-Day Window | Actual (`y`) | Predicted (`y_hat`) | Error (`y - y_hat`) | Squared Error | APE (`%`) | sAPE (`%`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| `0` | `2012-08-06` | `2012-08-07..2012-08-13` | `47605.0` | `44032.88` | `+3572.12` | `12,760,016.07` | `7.50%` | `7.80%` |
| `1` | `2012-08-07` | `2012-08-08..2012-08-14` | `47116.0` | `43490.58` | `+3625.42` | `13,143,657.25` | `7.69%` | `8.00%` |
| `2` | `2012-08-08` | `2012-08-09..2012-08-15` | `46929.0` | `42999.57` | `+3929.43` | `15,440,402.33` | `8.37%` | `8.74%` |
| `138` | `2012-12-22` | `2012-12-23..2012-12-29` | `10711.0` | `33963.90` | `-23252.90` | `540,697,542.45` | `217.09%` | `104.10%` |

---

## 3. Audit of Best Model Selection (Unbiased Validation vs. Retrospective Test)

### Finding
- Within each individual scenario, hyperparameter tuning used **validation RMSE only** (unbiased).
- However, across the 6 competing scenarios, `reports/metrics/experiment_results_all.json` (`best_by_horizon`) and the original `get_best_model()` ranked winners by **`test_rmse`**. Choosing a winning scenario based on test-set performance after viewing all 6 models is a **retrospective post-hoc evaluation**, not an unbiased model selection procedure.

### Comparison Table

| Horizon | Selection Method | Selected Scenario | Model & PCA | Val RMSE | Test RMSE | Test MAE | Test sMAPE |
|---|---|---|---|---:|---:|---:|---:|
| **Daily** | **Unbiased Validation (`argmin val_rmse`)** | **Scenario 4** | **Stacked LSTM (PCA=True)** | **1096.25** | 1489.08 | **1199.15** | 24.70% |
| **Daily** | Retrospective Test Evaluation (`argmin test_rmse`) | Scenario 3 | Simple LSTM (PCA=True) | 1109.50 | **1469.24** | 1219.08 | 24.87% |
| **Weekly** | **Unbiased Validation (`argmin val_rmse`)** | **Scenario 2** | **Stacked LSTM (PCA=False)** | **4406.11** | 8817.05 | 7392.99 | 19.84% |
| **Weekly** | Retrospective Test Evaluation (`argmin test_rmse`) | Scenario 1 | Simple LSTM (PCA=False) | 4609.02 | **8231.19** | **6700.70** | **18.14%** |

### Remediation Applied
Updated `get_best_model()` and `load_best_model()` in `src/pipelines/experiment_runner.py` to default to `selection_split="val"` (`selection_basis="unbiased_validation_selection"`), while supporting `selection_split="test"` explicitly labeled as `selection_basis="retrospective_test_evaluation"`.

---

## 4. Audit of Persisted Model Artifacts (`12/12` Bundles)

Every bundle under `models/<family>/scenario_{1..6}_{daily,weekly}/` was reloaded from disk, inspected for preprocessor/PCA/target-scaler/shape metadata, and re-evaluated on test inputs to compare against saved `actual_vs_predicted.json`:

| Scenario | Horizon | PCA | Feature Dims | Persisted Model Shape | Target Scaler | Test `n` | Max Reload Abs Diff |
|---:|---|---|---:|---|---|---:|---:|
| 1 | Daily | `False` | 29 | `(None, 14, 29)` | `True` | 147 | `0.00e+00` |
| 2 | Daily | `False` | 29 | `(None, 14, 29)` | `True` | 147 | `0.00e+00` |
| 3 | Daily | `True` | 13 | `(None, 14, 13)` | `True` | 147 | `0.00e+00` |
| 4 | Daily | `True` | 13 | `(None, 14, 13)` | `True` | 147 | `0.00e+00` |
| 5 | Daily | `False` | 29 | `n_features_in_=29` | `False` | 147 | `2.73e-12` |
| 6 | Daily | `True` | 13 | `n_features_in_=13` | `False` | 147 | `3.64e-12` |
| 1 | Weekly | `False` | 29 | `(None, 14, 29)` | `True` | 141 | `0.00e+00` |
| 2 | Weekly | `False` | 29 | `(None, 14, 29)` | `True` | 141 | `0.00e+00` |
| 3 | Weekly | `True` | 13 | `(None, 14, 13)` | `True` | 141 | `0.00e+00` |
| 4 | Weekly | `True` | 13 | `(None, 14, 13)` | `True` | 141 | `0.00e+00` |
| 5 | Weekly | `False` | 29 | `n_features_in_=29` | `False` | 141 | `1.09e-11` |
| 6 | Weekly | `True` | 13 | `n_features_in_=13` | `False` | 141 | `1.46e-11` |

---

## 5. Summary of Discrepancies & Recommendations

1. **Discrepancy 1 (Documentation Wording):** `docs/MODELING.md` listed unique hyperparameter values alongside `(6 candidates)` / `(12 candidates)`, which could be misread as a Cartesian product (`16 / 36 / 324`). **Resolved** in `docs/MODELING.md`.
2. **Discrepancy 2 (Model Selection Criterion):** `get_best_model()` previously defaulted to test RMSE. **Resolved** by changing the default to `selection_split="val"` and explicitly labeling `selection_split="test"` as retrospective evaluation.
3. **Final Validity Conclusion:** No retraining is required. All `12` persisted models, preprocessing pipelines, metrics, and plots from Milestone 4 are numerically verified and valid.
