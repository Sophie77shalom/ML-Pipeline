from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    source: str = "bundled"
    dataset: str = "breast_cancer"
    csv_path: str | None = None
    target_column: str = "target"
    test_size: float = 0.2


@dataclass
class TrainingConfig:
    models: list[str] = field(
        default_factory=lambda: ["logistic_regression", "random_forest", "gradient_boosting"]
    )
    cv_folds: int = 5
    scoring: str = "roc_auc"
    n_jobs: int = -1


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class Config:
    seed: int = 42
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)


def _build_section(cls: type, values: Any) -> Any:
    if values is None:
        return cls()
    if not isinstance(values, dict):
        raise ValueError(f"Config section {cls.__name__} must be a mapping, got {type(values).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {unknown}. Known keys: {sorted(known)}")
    return cls(**values)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")
    known = {"seed", "output_dir", "data", "training", "serve"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}. Known keys: {sorted(known)}")

    cfg = Config(
        seed=int(raw.get("seed", 42)),
        output_dir=str(raw.get("output_dir", "runs")),
        data=_build_section(DataConfig, raw.get("data")),
        training=_build_section(TrainingConfig, raw.get("training")),
        serve=_build_section(ServeConfig, raw.get("serve")),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if not 0 < cfg.data.test_size < 1:
        raise ValueError("data.test_size must be between 0 and 1")
    if cfg.data.source not in {"bundled", "csv"}:
        raise ValueError("data.source must be 'bundled' or 'csv'")
    if cfg.data.source == "csv" and not cfg.data.csv_path:
        raise ValueError("data.csv_path is required when data.source is 'csv'")
    if cfg.training.cv_folds < 2:
        raise ValueError("training.cv_folds must be >= 2")
    if not cfg.training.models:
        raise ValueError("training.models must contain at least one model")
    if not 0 < cfg.serve.port < 65536:
        raise ValueError("serve.port must be a valid TCP port")


def to_dict(cfg: Config) -> dict[str, Any]:
    return asdict(cfg)
