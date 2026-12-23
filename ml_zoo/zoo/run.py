from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import plots
from .algorithms import CLASSIFIERS, CLUSTERERS, PCA_COMPONENTS, REGRESSORS
from .data import load_classification_data, load_clustering_data, load_regression_data
from .report import write_report

_CLUSTER_TITLES = {
    "k_means": "K-means",
    "gaussian_mixture": "Gaussian mixture",
    "dbscan": "DBSCAN",
    "agglomerative": "Agglomerative",
}


def _select(registry: dict[str, Any], only: Sequence[str] | None, kind: str) -> dict[str, Any]:
    if not only:
        return dict(registry)
    missing = [name for name in only if name not in registry]
    if missing:
        raise ValueError(f"Unknown {kind} {missing}. Available: {sorted(registry)}")
    return {name: registry[name] for name in only}


def _binary_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_classification(
    output_dir: Path,
    seed: int = 42,
    cv: int = 0,
    only: Sequence[str] | None = None,
) -> dict[str, Any]:
    data = load_classification_data(seed=seed)
    algorithms = _select(CLASSIFIERS, only, "classifier")
    X_full = np.vstack([data.X_train, data.X_test])
    y_full = np.concatenate([data.y_train, data.y_test])
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed) if cv else None

    rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    matrix_panels: list[tuple[str, np.ndarray, np.ndarray]] = []
    roc_panels: list[tuple[str, np.ndarray, np.ndarray]] = []

    for name, algorithm in algorithms.items():
        model = make_pipeline(StandardScaler(), algorithm.build(seed))
        if cv:
            started = time.perf_counter()
            scores = cross_validate(
                model,
                X_full,
                y_full,
                cv=splitter,
                scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
            )
            seconds = time.perf_counter() - started
            row: dict[str, Any] = {"algorithm": name}
            for metric in ("accuracy", "f1", "roc_auc"):
                values = scores[f"test_{metric}"]
                row[metric] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values))
            row["fit_seconds"] = seconds
            model.fit(data.X_train, data.y_train)
        else:
            started = time.perf_counter()
            model.fit(data.X_train, data.y_train)
            seconds = time.perf_counter() - started
            predictions = model.predict(data.X_test)
            row = {
                "algorithm": name,
                "accuracy": float(accuracy_score(data.y_test, predictions)),
                "f1": float(f1_score(data.y_test, predictions)),
                "roc_auc": float(roc_auc_score(data.y_test, _binary_scores(model, data.X_test))),
                "fit_seconds": seconds,
            }

        fitted[name] = model
        matrix_panels.append((name, data.y_test, model.predict(data.X_test)))
        roc_panels.append((name, data.y_test, _binary_scores(model, data.X_test)))
        rows.append(row)

    columns = ["algorithm", "accuracy", "f1", "roc_auc", "fit_seconds"]
    if cv:
        columns = [
            "algorithm",
            "accuracy",
            "accuracy_std",
            "f1",
            "f1_std",
            "roc_auc",
            "roc_auc_std",
            "fit_seconds",
        ]

    plots.confusion_matrices(matrix_panels, data.class_names, output_dir / "confusion_matrices.png")
    plots.roc_curves(roc_panels, output_dir / "roc_curves.png")

    best = max(rows, key=lambda row: row["accuracy"])
    importance = permutation_importance(
        fitted[best["algorithm"]],
        data.X_test,
        data.y_test,
        scoring="accuracy",
        n_repeats=5,
        random_state=seed,
    )
    top = np.argsort(importance.importances_mean)[-15:]
    plots.feature_importance(
        [data.feature_names[i] for i in top],
        importance.importances_mean[top],
        importance.importances_std[top],
        best["algorithm"],
        output_dir / "feature_importance.png",
    )

    return {
        "dataset": data.name,
        "mode": f"{cv}-fold cross-validation" if cv else "75/25 holdout",
        "columns": columns,
        "results": rows,
        "best_model": best["algorithm"],
        "plots": {
            "confusion_matrices": "confusion_matrices.png",
            "roc_curves": "roc_curves.png",
            "feature_importance": "feature_importance.png",
        },
    }


def evaluate_regression(
    output_dir: Path,
    seed: int = 42,
    cv: int = 0,
    only: Sequence[str] | None = None,
) -> dict[str, Any]:
    data = load_regression_data(seed=seed)
    algorithms = _select(REGRESSORS, only, "regressor")
    X_full = np.vstack([data.X_train, data.X_test])
    y_full = np.concatenate([data.y_train, data.y_test])
    splitter = KFold(n_splits=cv, shuffle=True, random_state=seed) if cv else None

    rows: list[dict[str, Any]] = []
    predictions_by_name: dict[str, np.ndarray] = {}

    for name, algorithm in algorithms.items():
        model = make_pipeline(StandardScaler(), algorithm.build(seed))
        if cv:
            started = time.perf_counter()
            scores = cross_validate(
                model,
                X_full,
                y_full,
                cv=splitter,
                scoring={
                    "rmse": "neg_root_mean_squared_error",
                    "mae": "neg_mean_absolute_error",
                    "r2": "r2",
                },
            )
            seconds = time.perf_counter() - started
            row: dict[str, Any] = {"algorithm": name}
            for metric in ("rmse", "mae"):
                values = -scores[f"test_{metric}"]
                row[metric] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values))
            row["r2"] = float(np.mean(scores["test_r2"]))
            row["r2_std"] = float(np.std(scores["test_r2"]))
            row["fit_seconds"] = seconds
            model.fit(data.X_train, data.y_train)
        else:
            started = time.perf_counter()
            model.fit(data.X_train, data.y_train)
            seconds = time.perf_counter() - started
            predictions = model.predict(data.X_test)
            row = {
                "algorithm": name,
                "rmse": float(np.sqrt(mean_squared_error(data.y_test, predictions))),
                "mae": float(mean_absolute_error(data.y_test, predictions)),
                "r2": float(r2_score(data.y_test, predictions)),
                "fit_seconds": seconds,
            }
        predictions_by_name[name] = model.predict(data.X_test)
        rows.append(row)

    columns = ["algorithm", "rmse", "mae", "r2", "fit_seconds"]
    if cv:
        columns = [
            "algorithm",
            "rmse",
            "rmse_std",
            "mae",
            "mae_std",
            "r2",
            "r2_std",
            "fit_seconds",
        ]

    top_four = sorted(rows, key=lambda row: row["r2"], reverse=True)[:4]
    panels = [
        (row["algorithm"], data.y_test, predictions_by_name[row["algorithm"]]) for row in top_four
    ]
    plots.regression_scatter(panels, output_dir / "regression_predictions.png")

    return {
        "dataset": data.name,
        "mode": f"{cv}-fold cross-validation" if cv else "75/25 holdout",
        "columns": columns,
        "results": rows,
        "plots": {"regression_predictions": "regression_predictions.png"},
    }


def _safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float | None:
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return None
    return float(silhouette_score(X[mask], labels[mask]))


def evaluate_clustering(
    output_dir: Path,
    seed: int = 42,
    only: Sequence[str] | None = None,
) -> dict[str, Any]:
    data = load_clustering_data()
    algorithms = _select(CLUSTERERS, only, "clusterer")
    rows: list[dict[str, Any]] = []
    labels_by_model: dict[str, np.ndarray] = {}

    for name, algorithm in algorithms.items():
        model = algorithm.build(seed)
        started = time.perf_counter()
        labels = model.fit_predict(data.X)
        seconds = time.perf_counter() - started
        rows.append(
            {
                "algorithm": name,
                "clusters": int(len(set(labels.tolist())) - (1 if -1 in labels else 0)),
                "noise": int((labels == -1).sum()),
                "silhouette": _safe_silhouette(data.X, labels),
                "adjusted_rand_index": float(adjusted_rand_score(data.y_true, labels)),
                "fit_seconds": seconds,
            }
        )
        labels_by_model[name] = labels

    pca = PCA(n_components=PCA_COMPONENTS, random_state=seed)
    coords = pca.fit_transform(data.X)
    panels = [("True species", data.y_true)] + [
        (_CLUSTER_TITLES.get(name, name), labels) for name, labels in labels_by_model.items()
    ]
    plots.cluster_panels(coords, panels, output_dir / "clusters.png")

    return {
        "dataset": data.name,
        "columns": [
            "algorithm",
            "clusters",
            "noise",
            "silhouette",
            "adjusted_rand_index",
            "fit_seconds",
        ],
        "results": rows,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "plots": {"clusters": "clusters.png"},
    }


def _format(value: Any) -> str:
    if value is None:Y
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _print_table(title: str, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    rows = list(rows)
    widths = {}
    for column in columns:
        cells = [column] + [_format(row.get(column)) for row in rows]
        widths[column] = max(len(cell) for cell in cells)

    print(f"\n{title}")
    print("  ".join(column.ljust(widths[column]) for column in columns))
    print("  ".join("-" * widths[column] for column in columns))
    for row in rows:
        print("  ".join(_format(row.get(column)).ljust(widths[column]) for column in columns))


def run(
    task: str = "all",
    seed: int = 42,
    cv: int = 0,
    only: Sequence[str] | None = None,
    output_dir: str = "output",
) -> dict[str, Any]:
    if cv == 1:
        raise ValueError("cv must be 0 (single holdout) or at least 2")
    if only and task == "all":
        raise ValueError("only=... requires a specific task (classification, regression, or clustering)")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "task": task,
        "seed": seed,
        "mode": f"{cv}-fold cross-validation" if cv else "75/25 holdout",
    }

    if task in ("all", "classification"):
        section = evaluate_classification(output, seed=seed, cv=cv, only=only)
        _print_table(
            f"CLASSIFICATION - {section['dataset']} ({section['mode']}, standardized features)",
            section["results"],
            section["columns"],
        )
        print(f"Best model by accuracy: {section['best_model']}")
        payload["classification"] = section

    if task in ("all", "regression"):
        section = evaluate_regression(output, seed=seed, cv=cv, only=only)
        _print_table(
            f"REGRESSION - {section['dataset']} ({section['mode']}, standardized features)",
            section["results"],
            section["columns"],
        )
        payload["regression"] = section

    if task in ("all", "clustering"):
        section = evaluate_clustering(output, seed=seed, only=only)
        _print_table(
            f"CLUSTERING - {section['dataset']} (standardized features)",
            section["results"],
            section["columns"],
        )
        variance = section["pca_explained_variance_ratio"]
        print(f"\nPCA: {len(variance)} components explain {sum(variance):.1%} of variance")
        payload["clustering"] = section

    report_path = write_report(payload, output)
    payload["report"] = report_path.name
    results_path = output / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nReport: {report_path}")
    print(f"Metrics: {results_path}")
    return payload


def _print_registry(title: str, registry: dict[str, Any]) -> None:
    print(f"\n{title} ({len(registry)})")
    for name, algorithm in registry.items():
        print(f"  {name:<32} {algorithm.description}")


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zoo",
        description="Run classic supervised and unsupervised ML algorithms on small datasets",
    )
    parser.add_argument(
        "task",
        nargs="?",
        default="all",
        choices=["all", "classification", "regression", "clustering", "list"],
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=0,
        help="number of cross-validation folds (0 = single 75/25 holdout)",
    )
    parser.add_argument("--only", default=None, help="comma-separated algorithm names")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args(argv)

    if args.task == "list":
        _print_registry("CLASSIFIERS", CLASSIFIERS)
        _print_registry("REGRESSORS", REGRESSORS)
        _print_registry("CLUSTERERS", CLUSTERERS)
        return 0

    if args.cv == 1:
        parser.error("--cv must be 0 (holdout) or at least 2")
    only = [name.strip() for name in args.only.split(",") if name.strip()] if args.only else None
    if only and args.task == "all":
        parser.error("--only requires a specific task (classification, regression, or clustering)")

    try:
        run(task=args.task, seed=args.seed, cv=args.cv, only=only, output_dir=args.output_dir)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    return 0
