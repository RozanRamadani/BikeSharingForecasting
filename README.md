# Bike Sharing Forecasting

> **Project Status:** **UAS Finalized (`feat/uas-finalization`) — `MinMaxScaler` Pipeline Verified, 12 Re-trained Model Bundles, Streamlit UI/UX Integrated, Academic Report Skeleton Ready, 78/78 Pytest Passing**
>
> This repository contains the complete **Bike Sharing Forecasting** system for **UAS Praktikum Machine Learning 2026/2027**: leakage-free `MinMaxScaler` + `PCA` backend pipelines, 12 verified model bundles across 6 scenarios × 2 horizons (96 tuning trials), the [`src.api`](src/api.py) Python contract, an interactive **Streamlit UI/UX application** ([`app.py`](app.py)), automated unit/integration tests, and an academic report skeleton ([`docs/report/`](docs/report/README.md)).

---

## 1. Project Overview & Scope Boundary

**Bike Sharing Forecasting (Backend & ML Core)** is a final practical project (*UAS Praktikum Machine Learning*, Academic Year 2026/2027) building a modular, reproducible, leakage-free bike rental demand (`cnt`) forecasting backend comparing Deep Learning and classical Machine Learning models.

- **In Scope (Backend & ML Engineering):** Dataset acquisition & validation, decision-oriented EDA, leakage-free chronological splitting, causal feature engineering, PCA feature extraction, sliding-window sequence generation, Simple LSTM, Stacked LSTM, Random Forest Regressor, 6 experiment scenarios, validation-based tuning, CPU evaluation & benchmarking, daily & weekly forecasting, model bundle persistence/loading, Pytest unit/contract tests, and backend technical documentation.
- **Out of Scope (Handled by Other Team Members):** Streamlit/Flask/HTML/CSS/JS frontend, dashboard UI/UX design, academic PDF reports, report chapter drafting, and presentation slides.

---

## 2. Forecasting Objectives & Targets

- **Target Variable:** `cnt` (total daily count of rental bikes).
- **Two Forecasting Horizons:**
  1. **Daily Forecasting (`predict_daily`):** Predict bike rental count (`cnt`) for the **next 1 day** (`t + 1`).
  2. **Weekly Forecasting (`predict_weekly`):** Predict cumulative bike rental count across the **next 7 days** (`sum(cnt[t+1 : t+8])`).
- Compare **Simple LSTM**, **Stacked LSTM**, and **Random Forest Regressor**, with and without **Principal Component Analysis (PCA)**, under identical chronological splits and CPU-only hardware constraints.

---

## 3. Dataset Source, Splitting & Artifact Reproducibility

- **Dataset:** UCI Bike Sharing Dataset — <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>
- **Primary File:** `data/raw/day.csv` (**731 daily rows**, `2011-01-01` through `2012-12-31`).
- **Leakage Control:** Columns `instant`, `casual`, and `registered` are **strictly excluded** from model input features (`casual + registered = cnt`). All engineered features (lags, rolling statistics, calendar & cyclical encodings) obey strict temporal causality—no future actual weather or target information is used.
- **Chronological Splitting (80% / 20%, No Shuffling):**
  - **Training Split (80% / 584 rows):** further divided chronologically into **inner train (467 rows)** and **validation (117 rows)**.
  - **Testing Split (20% / 147 rows):** held out strictly for final unbiased evaluation.
  - Transformers (`MinMaxScaler`, `PCA`) and LSTM target scalers (`MinMaxScaler`) are fitted **only on the training split** per UAS module requirements.
- **Included Artifacts & Reproduction Commands:**
  - `data/raw/day.csv`, `data/raw/Readme.txt`, and all **12 verified scenario model bundles** under `models/` are tracked directly in Git so downstream consumers can run `src.api` inference and `pytest` immediately after cloning without retraining.
  - Optional `data/raw/hour.csv` and transient `data/processed/` caches are excluded from Git via `.gitignore`.
  - To re-download raw UCI files (`day.csv` and `hour.csv`) or reproduce all 12 model bundles from scratch:
    ```powershell
    python -m src.data.acquire
    python -m src.pipelines.experiment_runner --scenarios all --horizons daily weekly
    ```

---

## 4. Six Experiment Scenarios & Evaluation Metrics

All six scenarios are evaluated across both **Daily** and **Weekly** horizons:

| Scenario | Model | PCA |
|---|---|---|
| 1 | Simple LSTM | No |
| 2 | Stacked LSTM | No |
| 3 | Simple LSTM | Yes |
| 4 | Stacked LSTM | Yes |
| 5 | Random Forest Regressor | No |
| 6 | Random Forest Regressor | Yes |

> **Academic Note:** The 6-scenario combination above represents the group's initial proposed design and **requires administrative confirmation from the course lecturer/coordinator**. It should not be treated as officially approved prior to confirmation.

### Evaluation Metrics & Default Model Selection

Every scenario and horizon is evaluated on the chronological test split using:
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error) and **sMAPE** (Symmetric MAPE)
- **Training Time** (seconds on CPU)
- **Testing / Inference Time** (seconds on CPU)

By default, `get_best_model()`, `load_best_model()`, `predict_daily()`, and `predict_weekly()` select the best model using unbiased validation performance (**`selection_split="val"`**):
- **Daily Default Best:** Scenario 1 — Simple LSTM (No PCA) (`Val RMSE = 1,044.01`, `Test RMSE = 1,273.17`)
- **Weekly Default Best:** Scenario 3 — Simple LSTM + PCA (`Val RMSE = 3,253.41`, `Test RMSE = 7,369.47`)

---

## 5. Backend Architecture & Directory Structure

The backend cleanly separates configuration, data ingestion/validation, causal feature engineering, leakage-free preprocessing, sequence generation, model training/tuning, evaluation/reporting, and inference behind a single public Python facade (`src.api`).

```text
BikeSharingForecasting/
├── .agents/skills/                # Domain agent skills (ml-project, time-series, model-evaluation, testing)
├── configs/
│   ├── default.yaml               # Paths, chronological split ratios, seeds, window/PCA settings
│   └── experiments.yaml           # Hyperparameter tuning candidates across Scenarios 1–6
├── data/
│   ├── raw/
│   │   ├── day.csv                # Primary UCI daily dataset (731 rows, tracked for inference/tests)
│   │   └── Readme.txt             # Official UCI dataset documentation
│   └── processed/                 # Transient processed preprocessor artifacts (ignored by Git)
├── docs/
│   ├── BACKEND_CONTRACT.md        # Finalized src.api Python integration contract & JSON schemas
│   ├── DATASET.md                 # Dataset provenance, schema validation & feature audit
│   ├── PREPROCESSING.md           # Leakage-free chronological split, causal features & PCA
│   ├── MODELING.md                # Model architectures, 96 tuning trials & 12-run benchmarks
│   └── MILESTONE_4_AUDIT.md       # Post-experiment forensic audit report
├── models/
│   ├── simple_lstm/               # Saved bundles for Scenarios 1 & 3 (daily, weekly)
│   ├── stacked_lstm/              # Saved bundles for Scenarios 2 & 4 (daily, weekly)
│   └── random_forest/             # Saved bundles for Scenarios 5 & 6 (daily, weekly)
├── reports/
│   ├── metrics/                   # Experiment tables (CSV/JSON) & tuning_summary.json
│   └── figures/                   # EDA (01–08) & evaluation comparison charts (09–12)
├── src/
│   ├── api.py                     # Public integration facade exporting all 9 contract functions
│   ├── config.py                  # Typed YAML configuration loader
│   ├── inference.py               # Daily/weekly inference engine, input validation & bundle execution
│   ├── sequence_generator.py      # Sliding-window LSTM (3D) & RF tabular (2D) builders
│   ├── data/                      # acquire.py, loader.py, validator.py, feature_audit.py
│   ├── eda/                       # run_eda.py (decision-oriented EDA summaries & plots)
│   ├── features/                  # engineering.py (24 causal features -> 29 encoded features)
│   ├── preprocessing/             # splitter.py, transformers.py (StandardScaler + PCA), pipeline.py
│   ├── models/                    # base.py, simple_lstm.py, stacked_lstm.py, random_forest.py
│   ├── evaluation/                # metrics.py, reporting.py
│   ├── pipelines/                 # experiment_runner.py (tuning, training, evaluation & model selection)
│   └── utils/                     # reproducibility.py (deterministic seeds across stdlib/numpy/tf)
├── tests/
│   ├── test_environment.py        # Python 3.11, CPU-only TensorFlow & core package checks
│   ├── test_data_and_config.py    # Config schema, dataset loading, leakage & audit tests
│   ├── test_preprocessing.py      # Chronological split, train-only PCA & zero future leakage tests
│   ├── test_models_and_experiments.py  # Model contracts, bundle persistence & Scenario 1–6 checks
│   ├── test_milestone4_audit.py   # Audit consistency checks across reports & docs
│   └── test_inference_and_api.py  # End-to-end tests for predict_daily(), predict_weekly() & src.api
├── AGENTS.md                      # Mandatory governance & anti-leakage rules
├── requirements.txt               # Python 3.11 CPU-only dependencies
├── .gitignore                     # Git exclusion & tracked-artifact rules
└── README.md                      # Project documentation
```

---

## 6. Installation, Running Streamlit UI & Tests (Windows PowerShell, CPU-Only)

- **Runtime:** Python **3.11 or 3.12** (64-bit, CPU-only; no CUDA/GPU dependency). Ensure Microsoft Visual C++ Redistributable (2015–2022 x64) is installed for TensorFlow on Windows.

1. **Clone the repository and navigate to the project root:**
   ```powershell
   git clone https://github.com/RozanRamadani/BikeSharingForecasting.git
   cd BikeSharingForecasting
   ```
2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install CPU-only backend, ML, and Streamlit UI dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. **Launch the Streamlit UI/UX web application:**
   ```powershell
   streamlit run app.py
   ```
   The web interface provides four pages integrated directly with `src.api`:
   - **Dashboard:** Project overview, UCI dataset stats, historical trend chart, and 6-scenario summary.
   - **Prediksi:** Daily (`t+1`) & Weekly (`sum t+1..t+7`) forecasting across Scenarios 1–6 via historical simulation, chronological test backtesting, or custom CSV upload.
   - **Evaluasi Model:** Complete MSE, RMSE, MAE, MAPE, sMAPE, training time, testing time tables, interactive comparisons, and PCA impact analysis.
   - **Rekomendasi Model Terbaik:** Unbiased validation-based (`selection_split="val"`) recommendations separately for Daily and Weekly horizons.
5. **Run the full automated verification suite (`pytest`):**
   ```powershell
   python -m pytest -v
   ```

---

## 7. Using `src.api` (Backend Python API)

All backend capabilities are exposed through [`src/api.py`](src/api.py) as documented in [`docs/BACKEND_CONTRACT.md`](docs/BACKEND_CONTRACT.md):

- `load_dataset()`
- `validate_dataset()`
- `preprocess_data()`
- `run_experiments()`
- `get_evaluation_results()`
- `get_best_model()`
- `load_best_model()`
- `predict_daily()`
- `predict_weekly()`

### Example Usage

```python
from src.api import (
    get_best_model,
    get_evaluation_results,
    load_best_model,
    load_dataset,
    predict_daily,
    predict_weekly,
)

# 1. Inspect validation-selected best models and evaluation benchmarks
best_daily_info = get_best_model(horizon="daily")   # default selection_split="val" -> Scenario 4
eval_summary = get_evaluation_results()

# 2. Run test-split forecasts (returns predictions + actual_vs_predicted + metrics)
daily_res = predict_daily()
weekly_res = predict_weekly()
print("Latest daily prediction:", daily_res["inference_summary"]["latest_prediction"])
print("Latest weekly prediction:", weekly_res["inference_summary"]["latest_prediction"])

# 3. Preload a bundle once for repeated custom live inference
bundle = load_best_model(horizon="daily")
recent_df = load_dataset().tail(35)  # >= 28 chronological rows required for LSTM
live_res = predict_daily(input_data=recent_df, model_bundle=bundle)
print("Custom live prediction:", live_res["predictions"][-1])
```

All returned payloads are 100% JSON-serializable Python dictionaries/lists containing `predictions`, `actual_vs_predicted`, `model`, `metrics`, `validation_metrics`, `scenario`, `preprocessing`, and `inference_summary`.

---

## 8. Running Tests (`pytest`)

Run the full automated verification suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified suite status: **`78 passed`** across all 7 test modules (`test_environment.py`, `test_data_and_config.py`, `test_preprocessing.py`, `test_models_and_experiments.py`, `test_milestone4_audit.py`, `test_inference_and_api.py`, and `test_ui_integration.py` including Streamlit `AppTest`).

### Academic Report & Handover Documentation
- Academic report skeleton (BAB I–V): [`docs/report/README.md`](docs/report/README.md)
- Experiment log & metrics summary: [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)
- Change history: [`CHANGELOG.md`](CHANGELOG.md)
- Team handover guide: [`HANDOVER.md`](HANDOVER.md)

---

## 9. Development Milestones (Backend Only)

> **Milestone Gate Policy:** Every milestone follows **Implementation → Testing → Audit → Explicit User Approval**.

- **Milestone 1 — Project Initialization, Contract & Scaffolding (Completed & Approved):** Repository structure, `AGENTS.md`, skills, `requirements.txt`, `.gitignore`, and initial `docs/BACKEND_CONTRACT.md`.
- **Milestone 2 (2A & 2B) — Environment Verification, Dataset Acquisition & EDA (Completed & Approved):** Python 3.11 `.venv` setup, official UCI `day.csv`/`hour.csv` download, schema/leakage validation, and decision-oriented EDA (`docs/DATASET.md`).
- **Milestone 3 — Leakage-Free Preprocessing, Feature Engineering & PCA (Completed & Approved):** Chronological 80/20 split, 24 causal engineered features (29 encoded), train-only `StandardScaler` & `PCA`, and sliding-window generation (`docs/PREPROCESSING.md`).
- **Milestone 4 — Model Development, 6-Scenario Experiments & Forensic Audit (Completed & Approved):** Simple LSTM, Stacked LSTM, Random Forest Regressor across Scenarios 1–6 × Daily/Weekly (96 predefined tuning trials), CPU benchmarks, model bundles, and forensic audit (`docs/MODELING.md`, `docs/MILESTONE_4_AUDIT.md`).
- **Milestone 5 — Backend Inference API, Integration Tests & Contract Finalization (Technically Completed & Audited, Awaiting Final Approval):** `predict_daily()`, `predict_weekly()`, validation-based model selection (`selection_split="val"`), hardened bundle loader, finalized `docs/BACKEND_CONTRACT.md`, and 59 passing Pytest tests.

---

## 10. Current Limitations

- **Python API Only (No HTTP REST Server Yet):** `src.api` is currently an **in-process Python library API** rather than a running HTTP REST API (e.g., FastAPI/Flask). Frontend applications running in Python on the same machine can import `src.api` directly; non-Python or remote web frontends will require a thin REST wrapper layer around `src.api` in a later integration step.
- **Minimum Chronological Context for Live Inference:** Passing custom `input_data` requires sorted, duplicate-free daily records with at least **28 chronological rows** for LSTM models (Scenarios 1–4) and **15 rows** for Random Forest models (Scenarios 5–6).
- **Strict Causal Weather Constraint:** Live predictions rely strictly on historical observations up to forecast origin `t` (plus calendar attributes of `t`); no future actual weather measurements are consumed.
- **Academic Scenario Approval:** As noted in Section 4, the 6-scenario experimental matrix still requires formal confirmation from the course lecturer/coordinator.
