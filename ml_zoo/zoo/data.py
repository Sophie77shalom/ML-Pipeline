from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Split:
    name: str
    task: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]


@dataclass(frozen=True)
class ClusteringData:
    name: str
    X: np.ndarray
    y_true: np.ndarray
    feature_names: list[str]
    class_names: list[str]


def load_classification_data(seed: int = 42, test_size: float = 0.25) -> Split:
    bunch = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        bunch.data, bunch.target, test_size=test_size, random_state=seed, stratify=bunch.target
    )
    return Split(
        name="breast_cancer",
        task="classification",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(bunch.feature_names),
        class_names=list(bunch.target_names),
    )


def load_regression_data(seed: int = 42, test_size: float = 0.25) -> Split:
    bunch = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        bunch.data, bunch.target, test_size=test_size, random_state=seed
    )
    return Split(
        name="diabetes",
        task="regression",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(bunch.feature_names),
        class_names=[],
    )


def load_clustering_data() -> ClusteringData:
    bunch = load_iris()
    X = StandardScaler().fit_transform(bunch.data)
    return ClusteringData(
        name="iris",
        X=X,
        y_true=bunch.target,
        feature_names=list(bunch.feature_names),
        class_names=list(bunch.target_names),
    )
