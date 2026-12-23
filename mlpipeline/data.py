from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn import datasets as sk_datasets

from .config import DataConfig

BUNDLED_DATASETS = {
    "breast_cancer": sk_datasets.load_breast_cancer,
    "iris": sk_datasets.load_iris,
    "wine": sk_datasets.load_wine,
    "digits": sk_datasets.load_digits,
}


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    name: str
    class_names: list[str] | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def _normalize(columns: list[str]) -> list[str]:
    normalized = [
        c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        for c in columns
    ]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Feature name normalization produced duplicate column names")
    return normalized


def _load_bundled(name: str) -> Dataset:
    if name not in BUNDLED_DATASETS:
        raise ValueError(f"Unknown bundled dataset {name!r}. Available: {sorted(BUNDLED_DATASETS)}")
    bunch = BUNDLED_DATASETS[name]()
    X = pd.DataFrame(bunch.data, columns=_normalize([str(c) for c in bunch.feature_names]))
    y = pd.Series(bunch.target, name="target")
    class_names = [str(n) for n in getattr(bunch, "target_names", [])] or None
    return Dataset(X=X, y=y, name=name, class_names=class_names)


def _load_csv(cfg: DataConfig) -> Dataset:
    if not cfg.csv_path:
        raise ValueError("data.csv_path is required when data.source is 'csv'")
    path = Path(cfg.csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    if cfg.target_column not in df.columns:
        raise ValueError(f"Target column {cfg.target_column!r} not found in {path}")
    y = df.pop(cfg.target_column)
    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(
            f"Non-numeric feature columns are not supported: {non_numeric}. "
            "Encode them before training or extend the preprocessing step."
        )
    return Dataset(X=df, y=y, name=path.stem)


def load_dataset(cfg: DataConfig) -> Dataset:
    if cfg.source == "bundled":
        dataset = _load_bundled(cfg.dataset)
    elif cfg.source == "csv":
        dataset = _load_csv(cfg)
    else:
        raise ValueError("data.source must be 'bundled' or 'csv'")

    if dataset.X.empty or dataset.X.shape[1] == 0:
        raise ValueError("Dataset has no feature columns")
    if len(dataset.X) != len(dataset.y):
        raise ValueError("Feature and target row counts differ")
    if dataset.y.isna().any():
        raise ValueError("Target column contains missing values")
    if dataset.y.nunique() < 2:
        raise ValueError("Target column must contain at least two classes")
    return dataset
