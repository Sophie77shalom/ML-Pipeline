from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def display_names(pipeline: Any, class_names: Sequence[str] | None) -> list[str]:
    labels = [str(c) for c in pipeline.classes_]
    if class_names and len(class_names) == len(labels):
        return [str(n) for n in class_names]
    return labels


def compute_metrics(pipeline: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    y_pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    binary = len(classes) == 2
    average = "binary" if binary else "macro"

    extra = {"zero_division": 0}
    if binary:
        extra["pos_label"] = classes[1]
        roc_auc = roc_auc_score((np.asarray(y) == classes[1]).astype(int), proba[:, 1])
    else:
        roc_auc = float(
            np.mean(
                [
                    roc_auc_score((np.asarray(y) == c).astype(int), proba[:, i])
                    for i, c in enumerate(classes)
                ]
            )
        )

    metrics: dict[str, Any] = {
        "n_test": int(len(y)),
        "n_classes": len(classes),
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average=average, **extra)),
        "recall": float(recall_score(y, y_pred, average=average, **extra)),
        "f1": float(f1_score(y, y_pred, average=average, **extra)),
        "roc_auc": float(roc_auc),
    }
    report = classification_report(y, y_pred, zero_division=0, output_dict=True)
    metrics["per_class"] = report
    return metrics


def write_classification_report(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    class_names: Sequence[str] | None,
    path: Path,
) -> None:
    names = display_names(pipeline, class_names)
    text = classification_report(y, pipeline.predict(X), target_names=names, zero_division=0)
    path.write_text(text, encoding="utf-8")


def plot_confusion_matrix(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    class_names: Sequence[str] | None,
    path: Path,
) -> None:
    names = display_names(pipeline, class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y,
        pipeline.predict(X),
        labels=list(pipeline.classes_),
        display_labels=names,
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Confusion matrix (test set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    class_names: Sequence[str] | None,
    path: Path,
) -> None:
    proba = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    names = display_names(pipeline, class_names)
    y_array = np.asarray(y)

    fig, ax = plt.subplots(figsize=(6, 5))
    if len(classes) == 2:
        y_binary = (y_array == classes[1]).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, proba[:, 1])
        ax.plot(fpr, tpr, label=f"{names[1]} (AUC={auc(fpr, tpr):.3f})")
    else:
        for i, name in enumerate(names):
            fpr, tpr, _ = roc_curve((y_array == classes[i]).astype(int), proba[:, i])
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curve (one-vs-rest)" if len(classes) > 2 else "ROC curve",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def feature_importance_table(pipeline: Any, feature_names: Sequence[str]) -> pd.DataFrame | None:
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return None
    if len(values) != len(feature_names):
        return None
    return (
        pd.DataFrame({"feature": list(feature_names), "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
