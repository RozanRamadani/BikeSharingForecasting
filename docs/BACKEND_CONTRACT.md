# Backend Integration Contract (`src.api`)

> **Status:** **Implemented, Finalized & Integrated with Streamlit UI (`MinMaxScaler`)**
>
> All nine public backend integration functions are implemented in `src.api`, tested end-to-end against persisted `MinMaxScaler` model bundles (`models/`), integrated into `app.py` via `src/ui_service.py`, and verified to return predictions exclusively on the **original `cnt` scale** (never normalized `[0, 1]` values).

---

## 1. Purpose & Scope Boundary

This repository covers **Backend Development and Machine Learning Engineering Only**. Frontend interfaces (e.g., Streamlit, Flask, HTML/CSS/JS dashboards) and academic reports/slides are developed separately by other group members.

The backend facade (`src.api`) allows frontend engineers to:
- Retrieve precomputed experiment evaluation results and model comparisons across all 6 scenarios without triggering model retraining.
- Select and load persisted models using **unbiased validation selection (`selection_split="val"`, default)** together with their exact paired preprocessing pipelines (`FeaturePreprocessor`, optional `PCA`, and `TargetScaler`).
- Execute **Daily (next 1 day)** and **Weekly (next 7 days total)** bike rental (`cnt`) predictions with built-in input validation and clear exception handling.

---

## 2. Public Interface Overview (`src.api`)

| Function | Purpose | Triggers Training? |
|---|---|---|
| `load_dataset()` | Load raw UCI Bike Sharing dataset chronologically | No |
| `validate_dataset()` | Validate schema, types, chronological order, and leakage flags | No |
| `preprocess_data()` | Chronological 80/20 split, causal features, train-only scaling/PCA, windowing | No |
| `run_experiments()` | Controlled tuning, training, evaluation, and bundle persistence | Yes (explicit) |
| `get_evaluation_results()` | Fetch saved metrics, PCA comparisons, and scenario metadata | No |
| `get_best_model()` | Rank scenarios (defaults to unbiased `selection_split="val"`) | No |
| `load_best_model()` | Load persisted model + paired `preprocessor` + `target_scaler` | No |
| `predict_daily()` | Predict next-1-day `cnt` in original scale | No |
| `predict_weekly()` | Predict cumulative next-7-day `cnt` in original scale | No |

---

## 3. Detailed Function Specifications

### 3.1 `load_dataset`
```python
def load_dataset(
    source_path: str | Path | None = None,
    granularity: Literal["daily", "hourly"] = "daily",
    config_path: str | Path = "configs/default.yaml",
    parse_dates: bool = True,
    sort_chronologically: bool = False,
) -> pd.DataFrame:
```
- **Behavior:** Reads `data/raw/day.csv` (or `hour.csv` / `source_path`) in read-only mode. Set `sort_chronologically=True` when preparing data for inference or splitting.

### 3.2 `validate_dataset`
```python
def validate_dataset(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> dict[str, Any]:
```
- **Behavior:** Validates schema, missing values, duplicates, chronological monotonicity, `cnt == casual + registered` consistency, and flags `casual`/`registered`/`instant` for exclusion.

### 3.3 `preprocess_data`
```python
def preprocess_data(
    df: pd.DataFrame,
    horizon: Literal["daily", "weekly"] = "daily",
    use_pca: bool = False,
    config_path: str | Path = "configs/default.yaml",
    save_artifacts: bool = False,
    weather_forecast: pd.DataFrame | None = None,
) -> dict[str, Any]:
```
- **Behavior:** Executes chronological split (`467` inner train / `117` val / `147` test), drops `instant`, `casual`, `registered`, fits imputers/encoder/`MinMaxScaler`/optional `PCA` strictly on Inner Train, and builds aligned 3D LSTM sequences and 2D Random Forest features.

### 3.4 `run_experiments`
```python
def run_experiments(
    scenarios: list[int] | None = None,
    horizons: list[Literal["daily", "weekly"]] | None = None,
    config_path: str | Path = "configs/default.yaml",
    exp_config_path: str | Path = "configs/experiments.yaml",
    force_retrain: bool = False,
) -> dict[str, Any]:
```
- **Behavior:** Loads cached bundles when `force_retrain=False`, or runs validation-only hyperparameter tuning, training, evaluation, and metric/figure export when `force_retrain=True`.

### 3.5 `get_evaluation_results`
```python
def get_evaluation_results(
    horizon: Literal["daily", "weekly"] | None = None,
    scenario_id: int | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
```
- **Behavior:** Reads `reports/metrics/experiment_results_all.json` without retraining. Returns `best_by_horizon`, `pca_comparison`, and `scenarios` filtered by `horizon` and/or `scenario_id`.

### 3.6 `get_best_model`
```python
def get_best_model(
    horizon: Literal["daily", "weekly"] = "daily",
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
```
- **Behavior:** Ranks evaluated scenarios for `horizon`. Defaults to **`selection_split="val"`** (`selection_basis="unbiased_validation_selection"`), selecting **Scenario 1 (Simple LSTM, No PCA)** for Daily (`Val RMSE = 1044.01`) and **Scenario 3 (Simple LSTM + PCA)** for Weekly (`Val RMSE = 3253.41`). Pass `selection_split="test"` only for explicit retrospective evaluation (`Scenario 1` Daily, `Scenario 1` Weekly).

### 3.7 `load_best_model`
```python
def load_best_model(
    horizon: Literal["daily", "weekly"] = "daily",
    scenario_id: int | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
```
- **Behavior:** Loads the persisted model (`model.keras` or `model.joblib`), paired `FeaturePreprocessor` (`preprocessor.joblib`), required `TargetScaler` (`target_scaler.joblib` for LSTMs), and `metadata.json`. Raises `FileNotFoundError` or `ValueError` with clear messages if any artifact is missing or corrupted.

### 3.8 `predict_daily`
```python
def predict_daily(
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
```
- **Input Modes:**
  - `input_data=None`: Evaluates on the chronological test split (`147` predictions, `2012-08-07` .. `2012-12-31`), returning populated `actual_vs_predicted`.
  - `input_data=df`: Validates DataFrame schema (requires `dteday`, `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `cnt`; `instant`/`casual`/`registered` are optional and always dropped), chronological ascending order, unique dates, finite non-negative `cnt`, and minimum row count (**`28`** rows for LSTM models due to 14-day lag + 14-day sequence window; **`15`** rows for Random Forest). Generates next-1-day `cnt` predictions up to `last_date + 1 day`.

### 3.9 `predict_weekly`
```python
def predict_weekly(
    input_data: pd.DataFrame | None = None,
    scenario_id: int | None = None,
    model_bundle: dict[str, Any] | None = None,
    selection_metric: Literal["rmse", "mae", "mape", "mse", "smape"] = "rmse",
    selection_split: Literal["val", "test"] = "val",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
```
- **Input Modes:** Identical validation contract to `predict_daily()`, predicting the **cumulative 7-day total `cnt`** (`sum(cnt[t+1:t+8])`) in original units (`141` test-split predictions when `input_data=None`, or cumulative 7-day forecast starting at `last_date + 1 day` when `input_data` is supplied).

---

## 4. Verified Actual Response Payload Example (`predict_daily()`)

Below is an excerpt of the **actual executed output** from `predict_daily()` (default `selection_split="val"`, loading **Scenario 4: Stacked LSTM + PCA**):

```json
{
  "predictions": [
    {
      "forecast_origin": "2012-08-06",
      "target_period": "2012-08-07",
      "target_start_date": "2012-08-07",
      "target_end_date": "2012-08-07",
      "predicted_cnt": 6212.431618573171
    }
  ],
  "actual_vs_predicted": [
    {
      "forecast_origin": "2012-08-06",
      "target_period": "2012-08-07",
      "target_start_date": "2012-08-07",
      "target_end_date": "2012-08-07",
      "actual_cnt": 7273.0,
      "predicted_cnt": 6212.431618573171,
      "residual": 1060.5683814268286
    }
  ],
  "model": {
    "name": "Stacked LSTM",
    "family": "stacked_lstm",
    "artifact_path": "models/stacked_lstm/scenario_4_daily/model.keras",
    "random_seed": 42,
    "hyperparameters": {
      "units": [64, 32],
      "num_layers": 2,
      "dropout": 0.2,
      "learning_rate": 0.001,
      "batch_size": 16,
      "epochs": 80,
      "patience": 12,
      "epochs_trained": 45,
      "best_epoch": 33
    },
    "target_scaling": {
      "method": "StandardScaler",
      "fit_on": "y_train_only",
      "mean": 3735.4396355353074,
      "scale": 1346.735634971436
    }
  },
  "metrics": {
    "mse": 2217353.5668328977,
    "rmse": 1489.0780929262567,
    "mae": 1199.1466519928508,
    "mape": 207.46495279456826,
    "smape": 24.696440476741266,
    "n_samples": 147,
    "zero_actual_excluded_count": 0,
    "train_time_sec": 14.623258999999962,
    "inference_time_sec": 0.10056020000047283
  },
  "scenario": {
    "scenario_id": 4,
    "model_type": "Stacked LSTM",
    "use_pca": true,
    "horizon": "daily",
    "split_strategy": "chronological_80_20",
    "input_representation": "14-day sequence (14x13)",
    "academic_status": "Initial group proposal — pending lecturer/coordinator confirmation"
  },
  "preprocessing": {
    "scaler": "StandardScaler",
    "pca_enabled": true,
    "pca_n_components": 13,
    "pca_cumulative_explained_variance": 0.9512620706974283,
    "window_size": 14,
    "dropped_columns": ["instant", "casual", "registered"]
  },
  "inference_summary": {
    "mode": "test_split_evaluation",
    "horizon": "daily",
    "target_unit": "cnt (next 1 day rental count)",
    "selection_split": "val",
    "n_predictions": 147,
    "min_predicted_cnt": 4110.022703218056,
    "max_predicted_cnt": 6826.816433712616,
    "mean_predicted_cnt": 5675.620975935797
  }
}
```

> **Note on `actual_vs_predicted`:** When predicting genuinely unseen future periods (e.g., passing the latest 28 chronological rows `df.tail(28)`), `actual_vs_predicted` is returned as `None` (in JSON: `null`) and `predictions[0]` contains `"forecast_origin": "2012-12-31"`, `"target_period": "2013-01-01"`, `"predicted_cnt": 4130.97562348316` (Daily) or `"target_period": "2013-01-01..2013-01-07"`, `"predicted_cnt": 28151.36941392797` (Weekly).

---

## 5. Frontend Integration Guide & Usage Examples

### Best Practices for Frontend Engineers
1. **Cache loaded bundles in UI state** (e.g., `@st.cache_resource` in Streamlit or app startup singleton in Flask/FastAPI) using `load_best_model(horizon="daily")` and `load_best_model(horizon="weekly")`, then pass `model_bundle=...` into `predict_daily()` / `predict_weekly()`.
2. **Never retrain from UI:** Use `get_evaluation_results()` and `get_best_model()` to display benchmark tables/charts without touching `run_experiments()`.
3. **Handle `actual_vs_predicted is None`:** Check `if result["actual_vs_predicted"] is not None:` before plotting Actual vs. Predicted overlays on custom unseen input windows.
4. **Distinguish Daily vs. Weekly units:** `predict_daily()` returns 1-day rental counts (`~4k–7k`), whereas `predict_weekly()` returns **7-day cumulative totals** (`~28k–43k`), not daily averages.
5. **Catch validation errors gracefully:** Wrap calls in `try ... except (ValueError, TypeError, FileNotFoundError) as exc:` to surface clear validation messages (e.g., missing columns, `< 28` historical rows, unsorted or duplicate dates).
6. **Academic Notice:** Display or note that the 6-scenario setup remains an initial group design pending lecturer/coordinator confirmation.

### Example A: Display Benchmark Comparison Without Retraining
```python
from src.api import get_best_model, get_evaluation_results

daily_eval = get_evaluation_results(horizon="daily")
for item in daily_eval["scenarios"]:
    print(
        f"Scenario {item['scenario']['scenario_id']} | "
        f"{item['model']['name']} (PCA={item['scenario']['use_pca']}) | "
        f"Val RMSE={item['split_metrics']['val']['rmse']:.2f} | "
        f"Test RMSE={item['metrics']['rmse']:.2f} | "
        f"Test sMAPE={item['metrics']['smape']:.2f}%"
    )

# Unbiased validation selection (default)
best_daily = get_best_model(horizon="daily", selection_metric="rmse", selection_split="val")
print("Validation-selected Daily Scenario:", best_daily["scenario_id"])
```

### Example B: Cached Inference (Test Backtest & Live 28-Day Window)
```python
from src.api import load_best_model, load_dataset, predict_daily, predict_weekly

# 1. Load once and cache
daily_bundle = load_best_model(horizon="daily")
weekly_bundle = load_best_model(horizon="weekly")

# 2. Test-split evaluation (includes actual_vs_predicted)
daily_test = predict_daily(model_bundle=daily_bundle)
weekly_test = predict_weekly(model_bundle=weekly_bundle)

# 3. Live forecast from last 28 chronological days
df_recent = load_dataset(granularity="daily", sort_chronologically=True).tail(28)
daily_next = predict_daily(input_data=df_recent, model_bundle=daily_bundle)
weekly_next = predict_weekly(input_data=df_recent, model_bundle=weekly_bundle)

print("Next 1-day forecast:", daily_next["predictions"][0])
print("Next 7-day total forecast:", weekly_next["predictions"][0])
```
