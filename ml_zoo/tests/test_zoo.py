from __future__ import annotations

import json
from pathlib import Path

import pytest

from zoo.algorithms import CLASSIFIERS, CLUSTERERS, REGRESSORS
from zoo.run import run

ARTIFACTS = [
    "confusion_matrices.png",
    "roc_curves.png",
    "feature_importance.png",
    "regression_predictions.png",
    "clusters.png",
    "report.md",
    "results.json",
]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("zoo_output")
    payload = run(task="all", seed=42, output_dir=str(output))
    return payload, output


def test_registries_cover_major_families() -> None:
    assert len(CLASSIFIERS) == 11
    assert len(REGRESSORS) == 10
    assert len(CLUSTERERS) == 4
    for name in ("logistic_regression", "extra_trees", "adaboost", "support_vector_machine"):
        assert name in CLASSIFIERS
    for name in ("elastic_net", "huber"):
        assert name in REGRESSORS
    assert "gaussian_mixture" in CLUSTERERS


def test_every_classifier_learns(full_run) -> None:
    rows = full_run[0]["classification"]["results"]
    assert len(rows) == len(CLASSIFIERS)
    for row in rows:
        assert row["accuracy"] > 0.85, row
        assert row["roc_auc"] > 0.9, row
        assert row["fit_seconds"] >= 0


def test_every_regressor_beats_mean(full_run) -> None:
    rows = full_run[0]["regression"]["results"]
    assert len(rows) == len(REGRESSORS)
    for row in rows:
        assert row["rmse"] > 0
        assert row["r2"] > 0, row


def test_clustering_finds_iris_structure(full_run) -> None:
    section = full_run[0]["clustering"]
    rows = {row["algorithm"]: row for row in section["results"]}
    assert rows["k_means"]["clusters"] == 3
    assert rows["k_means"]["adjusted_rand_index"] > 0.4
    assert rows["gaussian_mixture"]["adjusted_rand_index"] > 0.45
    assert len(section["pca_explained_variance_ratio"]) == 2


def test_artifacts_written(full_run) -> None:
    payload, output = full_run
    for name in ARTIFACTS:
        assert (output / name).exists(), f"missing artifact: {name}"

    report = (output / "report.md").read_text(encoding="utf-8")
    assert "ML Zoo report" in report
    assert "confusion_matrices.png" in report

    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert saved["task"] == "all"
    assert saved["report"] == "report.md"
    assert len(saved["classification"]["results"]) == len(CLASSIFIERS)


def test_cross_validation_and_only(tmp_path: Path) -> None:
    payload = run(
        task="classification",
        cv=3,
        only=["logistic_regression"],
        output_dir=str(tmp_path),
    )
    rows = payload["classification"]["results"]
    assert len(rows                                ) == 1
    row = rows[0]
    assert "accuracy_std" in row and "roc_auc_std" in row
    assert 0.0 <= row["accuracy"] <= 1.0
    assert payload["classification"]["mode"] == "3-fold cross-validation"
    assert (tmp_path / "report.md").exists()


def test_unknown_algorithm_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run(task="classification", only=["not_an_algorithm"], output_dir=str(tmp_path))


def test_single_fold_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run(task="classification", cv=1, output_dir=str(tmp_path))
