# AGENTS.md — Engineering Governance & Mandatory Rules

This file defines the mandatory rules, architectural constraints, and academic requirements for AI coding agents working on the **Bike Sharing Forecasting** project (UAS Praktikum Machine Learning, Academic Year 2026/2027).

---

## 1. Project Context

- **Project Name:** Bike Sharing Forecasting
- **Repository Scope:** **Backend Development & Machine Learning Engineering Only** (frontend UI and academic report/slides are handled separately by other team members)
- **Objective:** Build a bike rental count forecasting backend comparing Deep Learning and Machine Learning approaches, exposed via a documented Python integration contract.
- **Dataset:** UCI Bike Sharing Dataset (`https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`)
- **Target Variable:** `cnt` (total count of rental bikes)
- **Data Split:** 80% training / 20% testing using a strict **chronological (time-based) split**
- **Forecasting Horizons:**
  1. **Daily forecasting:** Predict bike rental count (`cnt`) for the next 1 day.
  2. **Weekly forecasting:** Predict total bike rental count (`cnt`) for the next 7 days.
- **Target Platform & Hardware Profile:**
  - Python 3.11 (CPU-only; no NVIDIA GPU / CUDA)
  - Intel Core i5-1235U, 24 GB RAM
  - TensorFlow/Keras (CPU), Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, PyYAML, Pytest

### Scope Boundary (Backend Only)

- **In Scope (16 Responsibilities):**
  1. Dataset acquisition and validation
  2. Exploratory data analysis (EDA) needed for preprocessing decisions
  3. Data preprocessing
  4. Feature engineering
  5. Feature extraction using PCA
  6. Time-series sequence generation
  7. Simple LSTM
  8. Stacked LSTM
  9. Random Forest Regressor
  10. Six experiment scenarios
  11. Hyperparameter tuning
  12. Model evaluation
  13. Daily and weekly forecasting
  14. Model persistence and loading
  15. Backend testing (Pytest)
  16. Backend technical documentation and integration contract
- **Out of Scope (Strictly Prohibited):**
  - Streamlit frontend, Flask frontend, HTML/CSS/JavaScript, dashboard UI, or UI design
  - Academic PDF report, report chapter drafting, or presentation slides
- **Milestone Gate:** Every milestone must complete **Implementation → Testing → Audit → Explicit User Approval** before advancing to the next milestone.

### Planned Experiment Scenarios (All Support Daily & Weekly Horizons)

| Scenario | Model | PCA |
|---|---|---|
| 1 | Simple LSTM | No |
| 2 | Stacked LSTM | No |
| 3 | Simple LSTM | Yes |
| 4 | Stacked LSTM | Yes |
| 5 | Random Forest Regressor | No |
| 6 | Random Forest Regressor | Yes |

> **Academic Note:** This 6-scenario combination represents the group's initial design proposal and **requires administrative confirmation from the lecturer/coordinator**. Do not claim or assume these choices have already been officially approved.

Every scenario must be evaluated using:
- MSE, RMSE, MAE, MAPE
- Training time
- Testing / inference time

---

## 2. Mandatory Rules for AI Coding Agents

1. **Never allow data leakage.** Keep training, validation, and testing data strictly isolated across all preprocessing, feature engineering, hyperparameter tuning, and evaluation steps.
2. **Never fit scalers, encoders, or PCA on testing data.** Fit transformers (`StandardScaler`, `MinMaxScaler`, `PCA`, etc.) **exclusively on the training split**, then apply `.transform()` to validation and testing splits.
3. **Never use future information as prediction input.** Maintain strict temporal causality: features at prediction origin `t` may only use observations available at or before `t`.
4. **Never use `casual` or `registered` columns as input features.** Because `casual + registered = cnt` identically, including either column as an input causes target leakage. Drop both before feature construction.
5. **Always use chronological splitting.** Split time-series data in chronological order (80% earliest records for training, 20% latest records for testing). Never use random train/test shuffling.
6. **Ensure identical preprocessing for training and inference.** Persist fitted scalers, PCA transformers, and feature schema metadata alongside trained models, and reuse the exact same pipeline during testing and downstream consumer/frontend integration inference via the backend contract.
7. **Fix and record random seeds.** Set and log seeds for `random`, `numpy`, `tensorflow`, and `scikit-learn` (`random_state`) in experiment configurations and output metadata.
8. **Measure and log training time and inference time.** Record wall-clock durations (e.g., via `time.perf_counter()`) for both model training and test-set inference across every scenario and horizon.
9. **Never fabricate evaluation results.** Report only actual metrics computed from executed code on real splits. Never invent, extrapolate, or manually alter metrics, timings, or plots.
10. **Never retrain models without a clear, documented necessity.** Only trigger retraining when data, preprocessing, architecture, or experiment configuration has changed or the user explicitly requests it.
11. **Write modular, testable code.** Separate concerns cleanly under `src/` (data ingestion, preprocessing/feature engineering, model definitions, training, evaluation, inference, and utilities) so components can be unit-tested independently under `tests/`.
12. **Use Python type hints and docstrings.** Annotate function/method parameters and return types using `typing` / Python 3.11 syntax, and provide concise docstrings for all important functions, classes, and modules.
13. **Store experiment configurations separately from code.** Keep hyperparameters, paths, seeds, window sizes, PCA variance thresholds, and horizon definitions in dedicated configuration files (e.g., YAML/JSON) rather than hardcoding magic numbers.
14. **Never modify academic requirements without user approval.** Do not alter the 6 scenarios, target variable (`cnt`), 80/20 chronological split, daily/weekly horizons, or required metrics unless explicitly approved by the user.
15. **Never execute `git commit`, `git push`, or modify Git remotes without explicit user permission.** Keep repository history under the user's direct control.
16. **Enforce backend-only scope.** Never create frontend/UI applications (Streamlit, Flask, HTML/CSS/JS, dashboards) or academic report/slide deliverables; expose clean, documented Python backend interfaces specified in `docs/BACKEND_CONTRACT.md`.
17. **Respect milestone gating.** Every milestone must pass implementation, automated testing, audit, and explicit user approval before starting the next milestone.

---

## 3. Agent Skills & Backend Contract Reference

Before implementing tasks in specific domains, consult the corresponding documentation:

- **Backend Integration Contract:** [`docs/BACKEND_CONTRACT.md`](docs/BACKEND_CONTRACT.md)
- **Project Architecture & Standards:** [`.agents/skills/ml-project/SKILL.md`](.agents/skills/ml-project/SKILL.md)
- **Time-Series & Leakage Prevention:** [`.agents/skills/time-series/SKILL.md`](.agents/skills/time-series/SKILL.md)
- **Model Evaluation & Benchmarking:** [`.agents/skills/model-evaluation/SKILL.md`](.agents/skills/model-evaluation/SKILL.md)
- **Testing & Verification with Pytest:** [`.agents/skills/testing/SKILL.md`](.agents/skills/testing/SKILL.md)
