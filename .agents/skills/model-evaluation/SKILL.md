---
name: model-evaluation
description: Evaluation metrics (MSE, RMSE, MAE, MAPE), CPU training/inference benchmarking, fair comparison across 6 scenarios, and actual vs. predicted analysis.
---

# Model Evaluation & Benchmarking Standards

Use these guidelines when evaluating all six scenarios across both daily and weekly forecasting horizons.

## 1. Required Error Metrics

Compute every metric on the **original target scale (`cnt`)** after inverse-transforming predictions if target scaling was applied during training:

- **MSE (Mean Squared Error):**
  $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
- **RMSE (Root Mean Squared Error):**
  $$\text{RMSE} = \sqrt{\text{MSE}}$$
- **MAE (Mean Absolute Error):**
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
- **MAPE (Mean Absolute Percentage Error, in %):**
  $$\text{MAPE} = \frac{100}{n} \sum_{i=1}^{n} \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$
  - **Zero-value safety rule:** Guard against `y_i == 0` (division by zero). Explicitly mask out zero actuals (or apply a documented small epsilon only if agreed) and log the count of excluded samples whenever `y_i == 0` occurs. Never silently return `inf` or `nan`.

## 2. Training & Inference Time Benchmarking

Measure execution times for every scenario and horizon using `time.perf_counter()`:

- **Training time (`train_time_sec`):** Elapsed seconds from the start of model fitting (including PCA/scaler fitting if timed consistently, or logged separately as `preprocess_time_sec` and `model_fit_time_sec`—apply the exact same boundary across all 6 scenarios).
- **Testing / inference time (`inference_time_sec`):** Elapsed seconds to run `.predict()` on the full test split (and optionally per-sample average latency in milliseconds).
- Run benchmarks on the target **CPU-only** hardware without concurrent heavy background workloads, and record hardware/environment metadata in the run output.

## 3. Fair Comparison Across the 6 Scenarios

To ensure scientifically valid comparisons between Scenario 1–6:

1. **Identical evaluation indices:** Align all models (Simple LSTM, Stacked LSTM, Random Forest; with and without PCA) to evaluate on the **exact same chronological test target timestamps** (accounting for lookback window offset `L` and horizon `H`).
2. **Identical target definition:** Verify Daily (`t + 1`) and Weekly (`sum(t+1..t+7)`) targets match element-for-element across all models.
3. **Separate horizon reporting:** Never average Daily and Weekly metrics together; store and report Daily and Weekly comparison tables separately in `reports/metrics/`.
4. **No fabricated numbers:** Every reported metric and timing must originate from logged experiment output files.

## 4. Actual vs. Predicted Analysis

For each scenario and horizon, generate reproducible diagnostic outputs in `reports/figures/` and `reports/metrics/`:

- **Time-series overlay plot:** Chronological plot of actual `cnt` vs. predicted `cnt` on the test period to inspect trend tracking, peak capture, and lag.
- **Residual analysis:** Residual plot (`y_true - y_pred` over time and vs. predicted values) plus residual distribution check to detect systematic bias, heteroscedasticity, or seasonal under/over-prediction.
- **Scenario comparison charts:** Side-by-side bar/table comparisons across Scenarios 1–6 for RMSE, MAE, MAPE, training time, and inference time.
