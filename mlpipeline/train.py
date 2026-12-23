from __future__ import annotations

import json
import logging
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config, to_dict
from .data import load_dataset
from .evaluate import (
    compute_metrics,
    display_names,
    feature_importance_table,
    plot_confusion_matrix,
    plot_roc_curves,
    write_classification_report,
)

logger = logging.getLogger(__name__)

MODEL_NAMES = ("logistic_regression", "random_forest", "gradient_boosting")


def _model_space(name: str, seed: int) -> tuple[Any, dict[str, list[Any]]]:
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000), {"model__C": [0.01, 0.1, 1.0, 10.0]}
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed), {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [1, 3],
        }
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed), {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        }
    raise ValueError(f"Unknown model {name!r}. Available: {list(MODEL_NAMES)}")


def build_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _macro_ovr_auc(y_true: Any, y_score: Any) -> float:
    scores = np.asarray(y_score)
    labels = np.asarray(y_true)
    classes = np.unique(labels)
    # sklearn's scorer passes 1-D positive-class scores for binary targets
    if scores.ndim == 1:
        return float(roc_auc_score((labels == classes[1]).astype(int), scores))
    if len(classes) == 2:
        return float(roc_auc_score((labels == classes[1]).astype(int), scores[:, 1]))
    return float(
        np.mean(
            [
                roc_auc_score((labels == label).astype(int), scores[:, i])
                for i, label in enumerate(classes)
            ]
        )
    )


def _scoring(name: str) -> Any:
    if name == "roc_auc":
        # Explicit scorer: sklearn's string "roc_auc" requires multi_class for >2 classes
        return make_scorer(_macro_ovr_auc, response_method="predict_proba")
    return name


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _python_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def run_training(cfg: Config) -> Path:
    started = time.perf_counter()
    unknown = [m for m in cfg.training.models if m not in MODEL_NAMES]
    if unknown:
        raise ValueError(f"Unknown models {unknown}. Available: {list(MODEL_NAMES)}")

    run_dir = Path(cfg.output_dir) / datetime.now().strftime("run_%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    logger.info("Run directory: %s", run_dir)

    dataset = load_dataset(cfg.data)
    logger.info(
        "Loaded dataset %r: %d rows, %d features, %d classes",
        dataset.name,
        len(dataset.X),
        dataset.X.shape[1],
        dataset.y.nunique(),
    )

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=cfg.data.test_size,
        random_state=cfg.seed,
        stratify=dataset.y,
    )
    logger.info("Split: %d train / %d test", len(X_train), len(X_test))

    cv = StratifiedKFold(n_splits=cfg.training.cv_folds, shuffle=True, random_state=cfg.seed)
    candidates: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}

    for name in cfg.training.models:
        estimator, grid = _model_space(name, cfg.seed)
        search = GridSearchCV(
            build_pipeline(estimator),
            param_grid=grid,
            scoring=_scoring(cfg.training.scoring),
            cv=cv,
            n_jobs=cfg.training.n_jobs,
            refit=True,
            error_score="raise",
        )
        n_combinations = math.prod(len(values) for values in grid.values())
        logger.info(
            "Tuning %s (%d parameter combinations x %d folds)", name, n_combinations, cfg.training.cv_folds
        )
        search.fit(X_train, y_train)
        best_params = {
            k.removeprefix("model__"): _python_scalar(v) for k, v in search.best_params_.items()
        }
        candidates[name] = {
            "best_cv_score": float(search.best_score_),
            "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "best_params": best_params,
            "n_candidates": len(search.cv_results_["params"]),
        }
        fitted[name] = search.best_estimator_
        logger.info("%s: %s=%.4f params=%s", name, cfg.training.scoring, search.best_score_, best_params)

    best_name = max(candidates, key=lambda m: candidates[m]["best_cv_score"])
    pipeline = fitted[best_name]
    logger.info("Selected model: %s", best_name)

    metrics = compute_metrics(pipeline, X_test, y_test)
    logger.info(
        "Test metrics: accuracy=%.4f f1=%.4f roc_auc=%.4f",
        metrics["accuracy"],
        metrics["f1"],
        metrics["roc_auc"],
    )

    class_names = dataset.class_names
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_names": dataset.feature_names,
            "class_names": display_names(pipeline, class_names),
            "model_name": best_name,
            "best_params": candidates[best_name]["best_params"],
            "metrics": metrics,
            "trained_at": created_at,
        },
        run_dir / "model.joblib",
    )

    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "model": best_name,
                "best_params": candidates[best_name]["best_params"],
                **metrics,
            },
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8"
    )
    write_classification_report(
        pipeline, X_test, y_test, class_names, run_dir / "classification_report.txt"
    )
    plot_confusion_matrix(
        pipeline, X_test, y_test, class_names, run_dir / "confusion_matrix.png"
    )
    plot_roc_curves(pipeline, X_test, y_test, class_names, run_dir / "roc_curve.png")

    importance = feature_importance_table(pipeline, dataset.feature_names)
    if importance is not None:
        importance.to_csv(run_dir / "feature_importances.csv", index=False)

    elapsed = time.perf_counter() - started
    manifest = {
        "run_dir": str(run_dir.resolve()),
        "created_at": created_at,
        "elapsed_seconds": round(elapsed, 2),
        "seed": cfg.seed,
        "dataset": {
            "name": dataset.name,
            "n_samples": int(len(dataset.X)),
            "n_features": int(dataset.X.shape[1]),
            "n_classes": int(dataset.y.nunique()),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
        "selected_model": best_name,
        "candidates": candidates,
        "metrics": metrics,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
        },
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8"
    )

    (Path(cfg.output_dir) / "LATEST").write_text(str(run_dir.resolve()), encoding="utf-8")
    logger.info("Artifacts written to %s in %.1fs", run_dir, elapsed)
    return run_dir
