from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def _format(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(_format(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _image(label: str, filename: str) -> list[str]:
    return [f"![{label}]({filename})", ""]


def write_report(payload: dict[str, Any], output_dir: Path) -> Path:
    lines = [
        "# ML Zoo report",
        "",
        f"Mode: {payload['mode']}  ",
        f"Seed: {payload['seed']}",
        "",
    ]

    if "classification" in payload:
        section = payload["classification"]
        lines += [
            "## Classification",
            "",
            f"Dataset: `{section['dataset']}` ({section['mode']}, standardized features)",
            "",
            markdown_table(section["results"], section["columns"]),
            "",
        ]
        for label, filename in [
            ("Confusion matrices", "confusion_matrices.png"),
            ("ROC curves", "roc_curves.png"),
            ("Permutation importance", "feature_importance.png"),
        ]:
            if filename in section["plots"].values():
                lines += _image(label, filename)

    if "regression" in payload:
        section = payload["regression"]
        lines += [
            "## Regression",
            "",
            f"Dataset: `{section['dataset']}` ({section['mode']}, standardized features)",
            "",
            markdown_table(section["results"], section["columns"]),
            "",
        ]
        if "regression_predictions" in section["plots"]:
            lines += _image("Predicted vs actual", section["plots"]["regression_predictions"])

    if "clustering" in payload:
        section = payload["clustering"]
        variance = sum(section["pca_explained_variance_ratio"])
        lines += [
            "## Clustering",
            "",
            f"Dataset: `{section['dataset']}` (standardized features)",
            "",
            markdown_table(section["results"], section["columns"]),
            "",
            f"PCA: {len(section['pca_explained_variance_ratio'])} components explain {variance:.1%} of variance",
            "",
        ]
        if "clusters" in section["plots"]:
            lines += _image("Clusters", section["plots"]["clusters"])

    lines += [
        "## Reproduce",
        "",
        "```bash",
        "cd ml_zoo",
        f"python -m zoo {payload['task'] if payload['task'] != 'all' else ''}".rstrip(),
        "```",
        "",
    ]

    path = output_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
