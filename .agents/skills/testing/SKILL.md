---
name: testing
description: Pytest unit testing standards for data validation, leakage-free preprocessing, model input/output contracts, and prediction reliability.
---

# Testing & Verification Standards (Pytest)

Every core module in `src/` should have corresponding fast, deterministic unit tests in `tests/` executable via `pytest`.

## 1. Pytest Layout & Conventions

- Mirror `src/` module structure in `tests/` (e.g., `tests/test_data.py`, `tests/test_preprocessing.py`, `tests/test_models.py`, `tests/test_evaluation.py`).
- Use **small deterministic synthetic DataFrames/arrays** created via `@pytest.fixture` so tests run quickly on CPU without requiring downloaded datasets or pre-trained model weights.
- Keep tests independent and idempotent (use `tmp_path` fixture for file I/O tests).

## 2. Data Validation Tests

Verify raw/cleaned dataset contracts:

- Required columns exist and types match expected schema (`dteday` parseable as datetime, `cnt` numeric and non-negative).
- Timestamps are strictly sorted chronologically and monotonic increasing after preprocessing.
- Missing values and invalid negative counts raise explicit validation errors.
- **Leakage column guard:** Explicitly assert that `casual` and `registered` are absent from the feature matrix `X` returned to any preprocessor or model.

## 3. Preprocessing & Split Tests

Verify temporal integrity and transformer behavior:

- **Chronological split:** Assert `max(train_dates) < min(test_dates)` and split proportions match 80% / 20% within rounding tolerance.
- **No fit-on-test leakage:** Test that modifying values in `X_test` does **not** change the fitted `mean_`, `scale_`, or PCA `components_` produced from `X_train`.
- **PCA & scaler contracts:** Verify output dimensions match `n_components` or variance threshold, finite values only (no `NaN`/`inf`), and target inverse-transform round-trips accurately (`np.allclose`).
- **Sliding window alignment:** Verify window `i` uses only timesteps `<= t_i` and maps to the exact Daily (`t_i + 1`) or Weekly (`sum(t_i+1..t_i+7)`) target without crossing the train/test split boundary.

## 4. Model Input/Output Contract Tests

Verify architecture wrappers without long training runs:

- **Simple LSTM & Stacked LSTM:** Assert accepted input shape is `(batch_size, timesteps, n_features)` and output shape matches `(batch_size, 1)` (or configured horizon shape). Test a 1-epoch smoke fit on tiny synthetic tensors.
- **Random Forest Regressor:** Assert accepted input shape is `(n_samples, n_features)` and output is 1D `(n_samples,)`.
- Verify both with-PCA and without-PCA configurations build cleanly from config objects.

## 5. Prediction & Evaluation Tests

- Assert predictions are finite (`np.isfinite(preds).all()`) and conform to expected shape.
- Assert reproducibility: running training/inference twice with the same fixed random seed on the same synthetic data yields identical (or within floating-point tolerance for TF CPU) predictions.
- Test metric edge cases: zero error gives `0.0` for MSE/RMSE/MAE/MAPE; zero actuals in MAPE are handled safely without `ZeroDivisionError` or `inf`.
