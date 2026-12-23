from __future__ import annotations

import base64
import json
import shutil

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from viewer import create_app
from viewer.data import safe_target
from viewer.markdown import render_markdown

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

RUN = "run_20260101-000000"


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@pytest.fixture()
def project(tmp_path):
    output = tmp_path / "ml_zoo" / "output"
    output.mkdir(parents=True)
    results = {
        "task": "all",
        "seed": 42,
        "mode": "75/25 holdout",
        "classification": {
            "dataset": "breast_cancer",
            "mode": "75/25 holdout",
            "columns": ["algorithm", "accuracy", "f1", "roc_auc", "fit_seconds"],
            "results": [
                {"algorithm": "gaussian_naive_bayes", "accuracy": 0.937, "f1": 0.949, "roc_auc": 0.987, "fit_seconds": 0.004},
                {"algorithm": "logistic_regression", "accuracy": 0.986, "f1": 0.989, "roc_auc": 0.998, "fit_seconds": 0.014},
            ],
            "best_model": "logistic_regression",
            "plots": {
                "confusion_matrices": "confusion_matrices.png",
                "roc_curves": "roc_curves.png",
                "feature_importance": "feature_importance.png",
            },
        },
        "regression": {
            "dataset": "diabetes",
            "columns": ["algorithm", "rmse", "mae", "r2", "fit_seconds"],
            "results": [
                {"algorithm": "ridge", "rmse": 53.2, "mae": 41.6, "r2": 0.486, "fit_seconds": 0.005},
            ],
            "plots": {"regression_predictions": "regression_predictions.png"},
        },
        "clustering": {
            "dataset": "iris",
            "columns": ["algorithm", "clusters", "noise", "silhouette", "adjusted_rand_index", "fit_seconds"],
            "results": [
                {"algorithm": "k_means", "clusters": 3, "noise": 0, "silhouette": 0.46, "adjusted_rand_index": 0.62, "fit_seconds": 0.03},
            ],
            "pca_explained_variance_ratio": [0.7, 0.26],
            "plots": {"clusters": "clusters.png"},
        },
        "report": "report.md",
    }
    _write_json(output / "results.json", results)
    for name in (
        "confusion_matrices.png",
        "roc_curves.png",
        "feature_importance.png",
        "regression_predictions.png",
        "clusters.png",
    ):
        (output / name).write_bytes(PNG)
    (output / "report.md").write_text("# Zoo report\n\nEleven classifiers.\n", encoding="utf-8")

    run_dir = tmp_path / "runs" / RUN
    run_dir.mkdir(parents=True)
    metrics = {
        "model": "logistic_regression",
        "best_params": {"C": 1.0},
        "n_test": 114,
        "n_classes": 2,
        "accuracy": 0.99,
        "precision": 0.991,
        "recall": 0.99,
        "f1": 0.9905,
        "roc_auc": 0.998,
        "per_class": {
            "0": {"precision": 0.98, "recall": 0.98, "f1-score": 0.98, "support": 42.0},
            "1": {"precision": 0.995, "recall": 0.995, "f1-score": 0.995, "support": 72.0},
            "accuracy": 0.99,
            "macro avg": {"precision": 0.9875, "recall": 0.9875, "f1-score": 0.9875, "support": 114.0},
            "weighted avg": {"precision": 0.99, "recall": 0.99, "f1-score": 0.99, "support": 114.0},
        },
    }
    manifest = {
        "run_dir": str(run_dir),
        "created_at": "2026-01-01T00:00:00+00:00",
        "elapsed_seconds": 12.5,
        "seed": 42,
        "dataset": {"name": "breast_cancer", "n_samples": 569, "n_features": 30, "n_classes": 2, "n_train": 455, "n_test": 114},
        "selected_model": "logistic_regression",
        "candidates": {
            "logistic_regression": {"best_cv_score": 0.9958, "cv_std": 0.005, "best_params": {"C": 1.0}, "n_candidates": 4},
            "random_forest": {"best_cv_score": 0.9905, "cv_std": 0.006, "best_params": {"max_depth": 8}, "n_candidates": 8},
        },
        "versions": {"python": "3.12.3", "scikit_learn": "1.9.1"},
    }
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "manifest.json", manifest)
    (run_dir / "config.yaml").write_text("seed: 42\ntraining:\n  scoring: roc_auc\n", encoding="utf-8")
    (run_dir / "classification_report.txt").write_text("precision recall f1-score support\n", encoding="utf-8")
    (run_dir / "feature_importances.csv").write_text(
        "feature,importance\nmean radius,0.5\nmean texture,0.25\n", encoding="utf-8"
    )
    for name in ("confusion_matrix.png", "roc_curve.png"):
        (run_dir / name).write_bytes(PNG)

    model = Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )
    features = ["mean radius", "mean texture", "mean area"]
    model.fit(
        pd.DataFrame(
            [[15.0, 18.0, 700.0], [14.0, 20.0, 650.0], [21.0, 26.0, 1300.0], [20.0, 24.0, 1200.0]],
            columns=features,
        ),
        [0, 0, 1, 1],
    )
    joblib.dump(
        {
            "pipeline": model,
            "feature_names": ["mean radius", "mean texture", "mean area"],
            "class_names": ["benign", "malignant"],
            "model_name": "logistic_regression",
            "best_params": {"C": 1.0},
            "metrics": {"accuracy": 0.99},
            "trained_at": "2026-01-01T00:00:00+00:00",
        },
        run_dir / "model.joblib",
    )
    (tmp_path / "runs" / "LATEST").write_text(f"{RUN}\n", encoding="utf-8")

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("seed: 42\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo project\n\nBrowse me.\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "input.csv").write_text(
        "mean radius,mean texture,mean area\n17.0,20.0,900.0\n20.0,24.0,1200.0\n", encoding="utf-8"
    )
    (tmp_path / "data" / "bad.csv").write_text("mean radius\n17.0\n", encoding="utf-8")
    return tmp_path


@pytest.fixture()
def client(project):
    return TestClient(create_app(project))


def test_dashboard_lists_latest_run(client):
    response = client.get("/")
    assert response.status_code == 200
    text = response.text
    assert "Project dashboard" in text
    assert RUN in text
    assert "logistic_regression" in text
    assert "0.9900" in text
    assert "Insights" in text
    assert "Weakest class in the latest run" in text
    assert "Zoo best classifier" in text


def test_bi_dashboard_page_renders_slicers_and_data(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    text = response.text
    assert "Performance dashboard" in text
    assert "Classifier comparison" in text
    assert "Best classifier" in text
    assert "Reset filters" in text
    assert 'id="bi-data"' in text
    assert '"latest":"run_20260101-000000"' in text
    assert 'id="run-select"' in text
    assert 'id="bi-tip"' in text
    assert 'id="scorecard"' in text
    assert 'id="export-csv"' in text
    assert "Classifier scorecard" in text


def test_bi_dashboard_api_shape(client):
    response = client.get("/api/dashboard")
    assert response.status_code == 200
    payload = response.json()
    assert payload["latest"] == RUN
    assert len(payload["runs"]) == 1
    assert payload["classification"]["best_model"] == "logistic_regression"
    assert len(payload["classification"]["results"]) == 2
    assert payload["regression"]["results"][0]["algorithm"] == "ridge"
    assert payload["clustering"]["results"][0]["clusters"] == 3
    assert payload["candidates"][0]["model"] == "logistic_regression"
    assert payload["candidates"][0]["cv_score"] == pytest.approx(0.9958)
    assert payload["runs"][0]["candidates"][0]["model"] == "logistic_regression"


def test_bi_dashboard_empty_project(tmp_path):
    empty = TestClient(create_app(tmp_path))
    page = empty.get("/dashboard")
    assert page.status_code == 200
    assert "no pipeline runs yet" in page.text
    assert '"runs":[]' in page.text
    api = empty.get("/api/dashboard").json()
    assert api["runs"] == []
    assert api["candidates"] == []
    assert api["classification"]["results"] == []


def test_zoo_page_renders_tables_and_plots(client):
    response = client.get("/zoo")
    assert response.status_code == 200
    text = response.text
    assert "Classification" in text
    assert "best" in text
    assert "gaussian_naive_bayes" in text
    assert "96.0% of the variance" in text
    assert "/files/ml_zoo/output/confusion_matrices.png" in text
    assert "/artifacts/ml_zoo/output/report.md" in text
    assert 'class="zoo-chart"' in text
    assert "gaussian_naive_bayes" in text


def test_pipeline_page_lists_runs(client):
    response = client.get("/pipeline")
    assert response.status_code == 200
    assert RUN in response.text
    assert "latest" in response.text


def test_run_detail_shows_metrics_and_candidates(client):
    response = client.get(f"/pipeline/{RUN}")
    assert response.status_code == 200
    text = response.text
    assert "Model selection (CV)" in text
    assert "random_forest" in text
    assert "max_depth=8" in text
    assert "Per-class report" in text
    assert "0.9905" in text
    assert f"/files/runs/{RUN}/confusion_matrix.png" in text
    assert "mean radius" in text
    assert "C=1.0" in text
    assert 'class="fi-chart"' in text
    assert 'class="support-chart"' in text
    assert "Model card" in text
    assert f"/playground?run={RUN}" in text
    assert "<svg" in text


def test_compare_shows_feature_importance_changes(project):
    second = _add_second_run(project)
    client = TestClient(create_app(project))
    text = client.get(f"/compare?a={RUN}&b={second}").text
    assert "Feature importance changes" in text
    assert "mean radius" in text and "mean texture" in text
    assert 'class="delta down"' in text
    assert 'class="delta up"' in text
    assert "Config differences" in text
    assert "seed: 43" in text
    assert 'class="diff-line add"' in text


def test_compare_report_download(project):
    second = _add_second_run(project)
    client = TestClient(create_app(project))
    response = client.get(f"/compare/report.md?a={RUN}&b={second}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert f'filename="{RUN}-vs-{second}.md"' in response.headers["content-disposition"]
    body = response.text
    assert body.startswith(f"# Comparison: `{RUN}` → `{second}`")
    assert "## Metric comparison" in body
    assert "## Feature importance changes" in body
    assert "mean radius" in body


def test_compare_report_requires_two_runs(client):
    assert client.get("/compare/report.md").status_code == 404


def test_importances_page_compares_runs(project):
    second = _add_second_run(project)
    client = TestClient(create_app(project))
    page = client.get("/importances")
    assert page.status_code == 200
    text = page.text
    assert "Feature importance across runs" in text
    assert 'class="fi-matrix"' in text
    assert "Raw importances" in text
    assert RUN in text and second in text
    assert "mean radius" in text
    assert "60.0%" in text


def test_importances_empty_project(tmp_path):
    empty = TestClient(create_app(tmp_path))
    page = empty.get("/importances")
    assert page.status_code == 200
    assert "No feature importances" in page.text


def _add_second_run(project):
    source = project / "runs" / RUN
    target = project / "runs" / "run_20260102-000000"
    shutil.copytree(source, target)
    metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
    metrics.update({"accuracy": 0.94, "f1": 0.95, "roc_auc": 0.99, "precision": 0.93, "recall": 0.94})
    (target / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["candidates"]["gradient_boosting"] = {
        "best_cv_score": 0.993,
        "cv_std": 0.004,
        "best_params": {"n_estimators": 100},
        "n_candidates": 3,
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (target / "feature_importances.csv").write_text(
        "feature,importance\nmean radius,0.4\nmean texture,0.35\n", encoding="utf-8"
    )
    (target / "config.yaml").write_text("seed: 43\ntraining:\n  scoring: roc_auc\n", encoding="utf-8")
    return target.name


def test_compare_requires_two_runs(client):
    response = client.get("/compare")
    assert response.status_code == 200
    text = response.text
    assert "Not enough runs" in text
    assert "Train at least two runs" in text


def test_compare_defaults_to_latest_two_and_shows_deltas(project):
    second = _add_second_run(project)
    client = TestClient(create_app(project))

    text = client.get("/compare").text
    assert text.count("Metric comparison") == 1
    assert RUN in text and second in text
    assert "Δ (B − A)" in text
    assert "Per-class F1" in text
    assert "Candidate CV scores" in text
    assert "gradient_boosting" in text
    assert 'class="delta down"' in text
    assert "Run A ahead on 5" in text

    explicit = client.get(f"/compare?a={RUN}&b={second}")
    assert explicit.status_code == 200
    assert f'value="{second}" selected' in explicit.text
    assert explicit.text.count("Metric comparison") == 1

    fallback = client.get("/compare?a=missing&b=missing")
    assert fallback.status_code == 200
    assert "Metric comparison" in fallback.text


def test_leaderboard_ranks_and_checks_health(project):
    second = _add_second_run(project)
    client = TestClient(create_app(project))

    page = client.get("/leaderboard")
    assert page.status_code == 200
    text = page.text
    assert "Run leaderboard" in text
    assert "Best run per model" in text
    assert "Best CV candidates" in text
    assert "gradient_boosting" in text
    assert "6/6" in text
    assert text.index(RUN) < text.index(second)
    assert "sorted by accuracy" in text
    assert 'id="leaderboard-data"' in text
    assert 'id="leaderboard-export"' in text
    assert 'leaderboard.csv' in text
    assert RUN in text.split('id="leaderboard-data"')[1]

    fastest = client.get("/leaderboard?sort=elapsed").text
    assert "sorted by elapsed" in fastest
    fallback = client.get("/leaderboard?sort=nonsense")
    assert fallback.status_code == 200
    assert "sorted by accuracy" in fallback.text

    (project / "runs" / second / "model.joblib").unlink()
    broken = client.get("/leaderboard").text
    assert "5/6" in broken
    assert "missing model.joblib" in broken


def test_leaderboard_empty_project(tmp_path):
    empty = TestClient(create_app(tmp_path))
    page = empty.get("/leaderboard")
    assert page.status_code == 200
    assert "No runs yet" in page.text


def test_api_runs_and_zoo(client):
    runs = client.get("/api/runs")
    assert runs.status_code == 200
    payload = runs.json()
    assert payload["runs"][0]["name"] == RUN
    assert payload["runs"][0]["accuracy"] == pytest.approx(0.99)

    zoo = client.get("/api/zoo")
    assert zoo.status_code == 200
    assert zoo.json()["classification"]["best_model"] == "logistic_regression"


def test_batch_page_lists_csv_files(client):
    page = client.get("/batch")
    assert page.status_code == 200
    text = page.text
    assert "Batch scoring" in text
    assert "data/input.csv" in text
    assert "mean radius" in text


def test_batch_predict_scores_csv(client):
    response = client.post("/batch-predict", data={"run": RUN, "path": "data/input.csv"})
    assert response.status_code == 200
    text = response.text
    assert "Rows scored" in text
    assert 'id="batch-download"' in text
    assert 'id="batch-data"' in text
    assert "Download predictions CSV" in text
    assert "mean radius" in text
    assert "prediction" in text


def test_batch_predict_reports_problems(client):
    missing = client.post("/batch-predict", data={"run": RUN, "path": "data/bad.csv"})
    assert missing.status_code == 200
    assert "missing feature columns" in missing.text

    absent = client.post("/batch-predict", data={"run": RUN, "path": "data/nope.csv"})
    assert absent.status_code == 200
    assert "CSV not found" in absent.text

    traversal = client.post("/batch-predict", data={"run": RUN, "path": "../escape.csv"})
    assert traversal.status_code == 200
    assert "inside the project root" in traversal.text

    no_run = client.post("/batch-predict", data={"run": "run_19700101-000000", "path": "data/input.csv"})
    assert no_run.status_code == 200
    assert "Pick a run with a saved model bundle" in no_run.text


def test_batch_empty_project_has_no_model(tmp_path):
    empty = TestClient(create_app(tmp_path))
    page = empty.get("/batch")
    assert page.status_code == 200
    assert "No saved model" in page.text


def test_playground_sensitivity_probe(client):
    response = client.post("/predict", data={"run": RUN, "f0": "17", "f1": "20", "f2": "900"})
    assert response.status_code == 200
    assert "Sensitivity" in response.text
    assert " pp" in response.text

    blank = client.post("/predict", data={"run": RUN})
    assert blank.status_code == 200
    assert "Sensitivity" not in blank.text


def test_data_explorer_profiles_bundled_dataset(client):
    response = client.get("/data")
    assert response.status_code == 200
    text = response.text
    assert "Data explorer" in text
    assert "mean radius" in text
    assert 'class="balance-chart"' in text
    assert 'class="heatmap"' in text
    assert 'class="mini-hist"' in text
    assert "Correlation heatmap" in text
    assert "Target correlation" in text
    assert 'class="target-corr"' in text

    iris = client.get("/data", params={"dataset": "iris"})
    assert iris.status_code == 200
    assert "setosa" in iris.text and "virginica" in iris.text

    diabetes = client.get("/data", params={"dataset": "diabetes"})
    assert diabetes.status_code == 200
    assert "Target range" in diabetes.text

    fallback = client.get("/data", params={"dataset": "nope"})
    assert fallback.status_code == 200
    assert "breast_cancer" in fallback.text


def test_api_predict_scores_json(client):
    response = client.post(
        "/api/predict",
        json={"run": RUN, "features": {"mean radius": 17.0, "mean texture": 20.0}},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["run"] == RUN
    assert payload["label"] in ("benign", "malignant")
    assert {p["class"] for p in payload["probabilities"]} == {"benign", "malignant"}
    assert sum(p["probability"] for p in payload["probabilities"]) == pytest.approx(1.0)

    missing = client.post("/api/predict", json={"run": RUN, "features": {}})
    assert missing.status_code == 200
    assert missing.json()["label"]

    bad = client.post("/api/predict", json={"run": RUN, "features": {"mean radius": "wide"}})
    assert bad.status_code == 400
    assert "must be numeric" in bad.json()["error"]

    unknown = client.post("/api/predict", json={"run": "run_19700101-000000", "features": {}})
    assert unknown.status_code == 404


def test_api_run_detail(client):
    response = client.get(f"/api/runs/{RUN}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == RUN
    assert payload["metrics"]["model"] == "logistic_regression"
    assert payload["model"]["feature_names"][0] == "mean radius"
    assert payload["model"]["class_names"] == ["benign", "malignant"]

    assert client.get("/api/runs/run_19700101-000000").status_code == 404
    assert client.get("/api/runs/not-a-run").status_code == 404


def test_run_report_markdown_download(client):
    response = client.get(f"/pipeline/{RUN}/report.md")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert "attachment" in response.headers["content-disposition"]
    text = response.text
    assert text.startswith(f"# Run `{RUN}`")
    assert "## Test metrics" in text
    assert "## Model selection (CV)" in text
    assert "## Feature importances" in text
    assert "## Reproduce" in text

    assert client.get("/pipeline/run_19700101-000000/report.md").status_code == 404
    assert client.get("/pipeline/not-a-run/report.md").status_code == 404


def test_model_card_markdown_download(client):
    response = client.get(f"/pipeline/{RUN}/model-card.md")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert f'filename="{RUN}-model-card.md"' in response.headers["content-disposition"]
    text = response.text
    assert text.startswith(f"# Model card: `{RUN}`")
    assert "## Intended use" in text
    assert "## Test metrics" in text
    assert "## Features (3)" in text
    assert "mean radius" in text
    assert "benign" in text
    assert '"C": 1.0' in text

    assert client.get("/pipeline/run_19700101-000000/model-card.md").status_code == 404


def test_run_detail_unknown_run_is_404(client):
    assert client.get("/pipeline/run_19700101-000000").status_code == 404
    assert client.get("/pipeline/not-a-run").status_code == 404


def test_latest_redirects_to_newest_run(client):
    response = client.get("/pipeline/latest", follow_redirects=False)
    assert response.status_code in (307, 308)
    assert response.headers["location"].endswith(RUN)
    assert client.get("/pipeline/latest", follow_redirects=True).status_code == 200


def test_artifact_browser_lists_and_links(client):
    root = client.get("/artifacts")
    assert root.status_code == 200
    assert "ml_zoo" in root.text and "runs" in root.text and "configs" in root.text
    assert 'id="listing-filter"' in root.text

    folder = client.get("/artifacts/ml_zoo/output")
    assert folder.status_code == 200
    assert "results.json" in folder.text
    assert "report.md" in folder.text


def test_json_and_csv_previews(client):
    payload = client.get("/artifacts/ml_zoo/output/results.json")
    assert payload.status_code == 200
    assert "best_model" in payload.text
    assert "<pre" in payload.text

    table_page = client.get(f"/artifacts/runs/{RUN}/feature_importances.csv")
    assert table_page.status_code == 200
    assert "<table>" in table_page.text
    assert "mean radius" in table_page.text
    assert "showing 2 of 2 data rows" in table_page.text


def test_markdown_and_image_previews(client):
    readme = client.get("/artifacts/README.md")
    assert readme.status_code == 200
    assert "Demo project" in readme.text
    assert "<h1>Demo project</h1>" in readme.text
    assert "<p>Browse me.</p>" in readme.text
    assert 'class="markdown"' in readme.text
    assert "Rendered Markdown" in readme.text

    image_page = client.get("/artifacts/ml_zoo/output/clusters.png")
    assert image_page.status_code == 200
    assert 'src="/files/ml_zoo/output/clusters.png"' in image_page.text


def test_markdown_renderer_formats_and_sanitizes():
    out = str(
        render_markdown(
            "# Title\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n"
            "[x](javascript:alert(1)) **bold** `code` <script>alert(1)</script>"
        )
    )
    assert "<h1>Title</h1>" in out
    assert "<table" in out and "<td>1</td>" in out
    assert "<strong>bold</strong>" in out
    assert "<code>code</code>" in out
    assert "javascript:" not in out
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_file_serving(client):
    response = client.get("/files/ml_zoo/output/clusters.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == PNG
    assert client.get("/files/ml_zoo").status_code == 404


def test_missing_paths_and_traversal_are_blocked(client):
    assert client.get("/artifacts/does-not-exist").status_code == 404
    assert client.get("/files/does-not-exist.txt").status_code == 404
    assert client.get("/files/..%2f..%2fetc%2fpasswd").status_code == 404
    assert client.get("/artifacts/..%2f..%2fetc%2fpasswd").status_code == 404


def test_safe_target_rejects_escapes(project):
    with pytest.raises(ValueError):
        safe_target(project, "../escape.txt")
    with pytest.raises(ValueError):
        safe_target(project, "C:/Windows/win.ini")
    assert safe_target(project, "README.md") == (project / "README.md").resolve()


def test_hidden_folders_are_not_listed(project, client):
    (project / ".secret").write_text("nope", encoding="utf-8")
    (project / ".venv").mkdir()
    (project / "mlpipeline.egg-info").mkdir()
    text = client.get("/artifacts").text
    assert ".secret" not in text
    assert ".venv" not in text
    assert "egg-info" not in text


def test_empty_project_renders_empty_states(tmp_path):
    empty = TestClient(create_app(tmp_path))
    dashboard = empty.get("/")
    assert dashboard.status_code == 200
    assert "No runs found" in dashboard.text
    zoo = empty.get("/zoo")
    assert zoo.status_code == 200
    assert "No results yet" in zoo.text
    assert empty.get("/pipeline/latest").status_code == 404
    assert empty.get("/artifacts").status_code == 200


def test_playground_renders_feature_form(client):
    response = client.get("/playground")
    assert response.status_code == 200
    text = response.text
    assert "Prediction playground" in text
    assert 'name="f0"' in text and 'name="f2"' in text
    assert "mean radius" in text
    assert f'value="{RUN}"' in text
    assert 'class="prediction-badge"' not in text
    assert 'id="pp-sample"' in text
    assert "Load dataset medians" in text
    assert 'id="pp-data"' in text
    assert '"mean radius"' in text


def test_playground_switches_run(client):
    response = client.get("/playground", params={"run": "missing-run"})
    assert response.status_code == 200
    assert f'value="{RUN}" selected' in response.text


def test_predict_post_scores_row(client):
    response = client.post("/predict", data={"run": RUN, "f0": "17", "f1": "22", "f2": "900"})
    assert response.status_code == 200
    text = response.text
    assert 'class="prediction-badge"' in text
    assert "benign" in text or "malignant" in text
    assert "prob-fill" in text
    assert "%" in text
    assert 'id="pp-download"' in text
    assert "-prediction.json" in text


def test_predict_blank_inputs_are_imputed(client):
    response = client.post("/predict", data={"run": RUN})
    assert response.status_code == 200
    assert 'class="prediction-badge"' in response.text


def test_predict_invalid_number_is_reported(client):
    response = client.post("/predict", data={"run": RUN, "f0": "abc"})
    assert response.status_code == 200
    text = response.text
    assert "expects a number" in text
    assert 'class="prediction-badge"' not in text
    assert 'value="abc"' in text


def test_playground_without_saved_model(tmp_path):
    empty = TestClient(create_app(tmp_path))
    page = empty.get("/playground")
    assert page.status_code == 200
    assert "No saved model" in page.text
    response = empty.post("/predict", data={"run": RUN})
    assert response.status_code == 200
    assert "No saved model" in response.text


def test_search_finds_runs_models_and_files(client):
    runs = client.get("/search", params={"q": "logistic"})
    assert runs.status_code == 200
    assert RUN in runs.text
    assert "logistic_regression" in runs.text
    assert "Model candidates" in runs.text

    files = client.get("/search", params={"q": "results.json"})
    assert files.status_code == 200
    assert "/artifacts/ml_zoo/output/results.json" in files.text

    algorithms = client.get("/search", params={"q": "naive"})
    assert algorithms.status_code == 200
    assert "gaussian_naive_bayes" in algorithms.text


def test_search_empty_and_unmatched(client):
    empty = client.get("/search")
    assert empty.status_code == 200
    assert "Search the project" in empty.text

    none = client.get("/search", params={"q": "zzz-no-such-thing"})
    assert none.status_code == 200
    assert "No matches" in none.text


def test_search_skips_hidden_folders(project, client):
    (project / ".secret").mkdir()
    (project / ".secret" / "hidden-match.txt").write_text("nope", encoding="utf-8")
    text = client.get("/search", params={"q": "hidden-match"}).text
    assert "hidden-match.txt" not in text
    assert "No matches" in text
