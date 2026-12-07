"""Centralized configuration loading and validation for the backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """Global project settings."""

    name: str
    random_seed: int
    hardware: str


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset locations, schema expectations, and leakage rules."""

    source_page: str
    official_urls: tuple[str, ...]
    raw_dir: Path
    processed_dir: Path
    daily_file: Path
    hourly_file: Path
    date_column: str
    target_column: str
    identifier_columns: tuple[str, ...]
    leakage_columns: tuple[str, ...]
    excluded_columns: tuple[str, ...]
    expected_daily_columns: tuple[str, ...]


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train/test split settings."""

    strategy: str
    train_ratio: float
    test_ratio: float
    validation_ratio_of_train: float = 0.2


@dataclass(frozen=True)
class PCAConfig:
    """Principal Component Analysis configuration (train-only fitting)."""

    enabled_scenarios: tuple[int, ...]
    variance_threshold: float
    svd_solver: str


@dataclass(frozen=True)
class PreprocessingConfig:
    """Leakage-free preprocessing, feature engineering, and sequence settings."""

    window_size: int
    lag_features: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    treat_zero_humidity_as_missing: bool
    imputation_strategy: str
    categorical_columns: tuple[str, ...]
    scaler: str
    pca: PCAConfig
    artifacts_dir: Path


@dataclass(frozen=True)
class HorizonSpec:
    """Forecasting horizon specification."""

    steps: int
    aggregation: str
    description: str


@dataclass(frozen=True)
class ReportsConfig:
    """Output directories for validation, EDA, metrics, and figures."""

    reports_dir: Path
    metrics_dir: Path
    figures_dir: Path


@dataclass(frozen=True)
class AppConfig:
    """Root application configuration container."""

    project: ProjectConfig
    dataset: DatasetConfig
    split: SplitConfig
    horizons: dict[str, HorizonSpec]
    preprocessing: PreprocessingConfig
    preprocessing_placeholder: dict[str, Any]
    models_placeholder: dict[str, Any]
    scenarios: dict[int, dict[str, Any]]
    reports: ReportsConfig


def _validate_official_uci_urls(urls: tuple[str, ...]) -> None:
    """Ensure every configured download URL uses HTTPS on archive.ics.uci.edu."""
    if not urls:
        raise ValueError("dataset.official_urls must contain at least one URL.")
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "archive.ics.uci.edu":
            raise ValueError(
                f"Non-official dataset URL rejected: {url!r}. "
                "Only https://archive.ics.uci.edu is permitted."
            )


def load_config(config_path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load and validate the centralized YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Validated ``AppConfig`` dataclass instance.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If mandatory invariants (chronological split, target ``cnt``,
            leakage exclusions, or official UCI URLs) are violated.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    project_raw = raw["project"]
    project = ProjectConfig(
        name=str(project_raw["name"]),
        random_seed=int(project_raw["random_seed"]),
        hardware=str(project_raw["hardware"]),
    )

    ds_raw = raw["dataset"]
    official_urls = tuple(str(u) for u in ds_raw["official_urls"])
    _validate_official_uci_urls(official_urls)

    target_column = str(ds_raw["target_column"])
    leakage_columns = tuple(str(c) for c in ds_raw["leakage_columns"])
    excluded_columns = tuple(str(c) for c in ds_raw["excluded_columns"])

    if target_column != "cnt":
        raise ValueError(f"Academic target column must be 'cnt', got {target_column!r}.")
    for col in ("casual", "registered"):
        if col not in leakage_columns or col not in excluded_columns:
            raise ValueError(
                f"Leakage column {col!r} must appear in both leakage_columns and excluded_columns."
            )

    dataset = DatasetConfig(
        source_page=str(ds_raw["source_page"]),
        official_urls=official_urls,
        raw_dir=Path(ds_raw["raw_dir"]),
        processed_dir=Path(ds_raw["processed_dir"]),
        daily_file=Path(ds_raw["daily_file"]),
        hourly_file=Path(ds_raw["hourly_file"]),
        date_column=str(ds_raw["date_column"]),
        target_column=target_column,
        identifier_columns=tuple(str(c) for c in ds_raw["identifier_columns"]),
        leakage_columns=leakage_columns,
        excluded_columns=excluded_columns,
        expected_daily_columns=tuple(str(c) for c in ds_raw["expected_daily_columns"]),
    )

    split_raw = raw["split"]
    strategy = str(split_raw["strategy"])
    train_ratio = float(split_raw["train_ratio"])
    test_ratio = float(split_raw["test_ratio"])
    validation_ratio_of_train = float(split_raw.get("validation_ratio_of_train", 0.2))
    if strategy != "chronological":
        raise ValueError(f"Split strategy must be 'chronological', got {strategy!r}.")
    if abs((train_ratio + test_ratio) - 1.0) >= 1e-9 or train_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, test_ratio={test_ratio}."
        )
    if not (0.0 < validation_ratio_of_train < 0.5):
        raise ValueError(
            f"validation_ratio_of_train must be in (0, 0.5), got {validation_ratio_of_train}."
        )
    split = SplitConfig(
        strategy=strategy,
        train_ratio=train_ratio,
        test_ratio=test_ratio,
        validation_ratio_of_train=validation_ratio_of_train,
    )

    prep_raw = raw["preprocessing"]
    pca_raw = prep_raw["pca"]
    pca_cfg = PCAConfig(
        enabled_scenarios=tuple(int(s) for s in pca_raw["enabled_scenarios"]),
        variance_threshold=float(pca_raw["variance_threshold"]),
        svd_solver=str(pca_raw["svd_solver"]),
    )
    preprocessing = PreprocessingConfig(
        window_size=int(prep_raw["window_size"]),
        lag_features=tuple(int(k) for k in prep_raw["lag_features"]),
        rolling_windows=tuple(int(w) for w in prep_raw["rolling_windows"]),
        treat_zero_humidity_as_missing=bool(prep_raw["treat_zero_humidity_as_missing"]),
        imputation_strategy=str(prep_raw["imputation_strategy"]),
        categorical_columns=tuple(str(c) for c in prep_raw["categorical_columns"]),
        scaler=str(prep_raw["scaler"]),
        pca=pca_cfg,
        artifacts_dir=Path(prep_raw["artifacts_dir"]),
    )

    horizons: dict[str, HorizonSpec] = {}
    for name, spec in raw["horizons"].items():
        horizons[str(name)] = HorizonSpec(
            steps=int(spec["steps"]),
            aggregation=str(spec["aggregation"]),
            description=str(spec["description"]),
        )

    scenarios: dict[int, dict[str, Any]] = {
        int(k): dict(v) for k, v in raw["scenarios"].items()
    }

    rep_raw = raw["reports"]
    reports = ReportsConfig(
        reports_dir=Path(rep_raw["reports_dir"]),
        metrics_dir=Path(rep_raw["metrics_dir"]),
        figures_dir=Path(rep_raw["figures_dir"]),
    )

    return AppConfig(
        project=project,
        dataset=dataset,
        split=split,
        horizons=horizons,
        preprocessing=preprocessing,
        preprocessing_placeholder=dict(raw["preprocessing_placeholder"]),
        models_placeholder=dict(raw["models_placeholder"]),
        scenarios=scenarios,
        reports=reports,
    )
