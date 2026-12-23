from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve


def confusion_matrices(
    panels: Sequence[tuple[str, np.ndarray, np.ndarray]],
    class_names: Sequence[str],
    path: Path,
) -> None:
    count = len(panels)
    columns = min(4, count)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, (name, y_true, y_pred) in zip(axes.ravel(), panels):
        ax.axis("on")
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        display_labels = class_names if len(class_names) == len(labels) else None
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=labels,
            display_labels=display_labels,
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        plt.setp(ax.get_yticklabels(), fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def roc_curves(panels: Sequence[tuple[str, np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, y_true, scores in panels:
        classes = np.unique(y_true)
        y_binary = (y_true == classes[-1]).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, scores)
        ax.plot(fpr, tpr, linewidth=1.4, label=f"{name} ({auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curves (test set)",
    )
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def regression_scatter(
    panels: Sequence[tuple[str, np.ndarray, np.ndarray]],
    path: Path,
) -> None:
    count = len(panels)
    columns = 2
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, (name, y_true, y_pred) in zip(axes.ravel(), panels):
        ax.axis("on")
        ax.scatter(y_true, y_pred, s=18, alpha=0.75, edgecolor="black", linewidth=0.2)
        low = float(min(y_true.min(), y_pred.min()))
        high = float(max(y_true.max(), y_pred.max()))
        ax.plot([low, high], [low, high], linestyle="--", color="grey", linewidth=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")

    fig.suptitle("Predicted vs actual (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_importance(
    names: Sequence[str],
    means: np.ndarray,
    stds: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    order = np.argsort(means)
    names = np.asarray(names)[order]
    means = np.asarray(means)[order]
    stds = np.asarray(stds)[order]

    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.32 * len(names))))
    ax.barh(names, means, xerr=stds, color="#4C78A8", alpha=0.85)
    ax.set_xlabel("Drop in accuracy when the feature is shuffled")
    ax.set_title(f"Permutation importance - {model_name} (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cluster_panels(
    coords: np.ndarray,
    panels: Sequence[tuple[str, np.ndarray]],
    path: Path,
) -> None:
    count = len(panels)
    columns = 2
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.6 * columns, 4.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, (title, labels) in zip(axes.ravel(), panels):
        ax.axis("on")
        noise = labels == -1
        ax.scatter(
            coords[~noise, 0],
            coords[~noise, 1],
            c=labels[~noise],
            cmap="tab10",
            s=28,
            edgecolor="black",
            linewidth=0.3,
        )
        if noise.any():
            ax.scatter(
                coords[noise, 0],
                coords[noise, 1],
                c="black",
                marker="x",
                s=35,
                linewidths=1.2,
                label="noise",
            )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")

    fig.suptitle("Iris clusters projected onto the first two principal components")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
