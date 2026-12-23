from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from mlpipeline.config import Config, DataConfig, TrainingConfig, load_config
from mlpipeline.data import load_dataset
from mlpipeline.serve import create_app
from mlpipeline.train import run_training

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ARTIFACTS = [
    "model.joblib",
    "metrics.json",
    "manifest.json",
    "config.yaml",
    "classification_report.txt",
    "confusion_matrix.png",
    "roc_curve.png",
    "feature_importances.csv",
]


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("runs")
    cfg = Config(
        seed=7,
        output_dir=str(output),
        data=DataConfig(test_size=0.25),
        training=TrainingConfig(models=["logistic_regression"], cv_folds=2, n_jobs=1),
    )
    return run_training(cfg)


@pytest.fixture(scope="module")
def client(trained_run: Path) -> TestClient:
    return TestClient(create_app(trained_run / "model.joblib"))


def test_loads_bundled_dataset() -> None:
    dataset = load_dataset(DataConfig())
    assert dataset.X.shape == (569, 30)
    assert dataset.feature_names == list(dataset.X.columns)
    assert dataset.y.nunique() == 2


def test_loads_default_config() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.data.dataset == "breast_cancer"
    assert cfg.training.cv_folds >= 2
    assert "logistic_regression" in cfg.training.models


def test_training_writes_artifacts(trained_run: Path) -> None:
    for name in EXPECTED_ARTIFACTS:
        assert (trained_run / name).exists(), f"missing artifact: {name}"

    bundle = joblib.load(trained_run / "model.joblib")
    assert len(bundle["feature_names"]) == 30
    assert bundle["pipeline"].named_steps["model"] is not None

    metrics = json.loads((trained_run / "metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0

    manifest = json.loads((trained_run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["n_train"] + manifest["dataset"]["n_test"] == 569
    assert manifest["versions"]["scikit_learn"]


def test_health_and_metadata(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    meta = client.get("/metadata").json()
    assert meta["n_features"] == 30
    assert len(meta["class_names"]) == 2


def test_predict_endpoint(client: TestClient) -> None:
    features = client.get("/metadata").json()["feature_names"]
    response = client.post(
        "/predict",
        json={"instances": [{name: 0.1 for name in features}, {name: 1.0 for name in features}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
    assert len(body["probabilities"]) == 2
    assert len(body["probabilities"][0]) == 2
    assert abs(sum(body["probabilities"][0]) - 1.0) < 1e-6


def test_predict_rejects_unknown_features(client: TestClient) -> None:
    response = client.post("/predict", json={"instances": [{"bogus": 1.0}]})
    assert response.status_code == 422


def test_predict_rejects_empty_instances(client: TestClient) -> None:
    response = client.post("/predict", json={"instances": []})
    assert response.status_code == 400
