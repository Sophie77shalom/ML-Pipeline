"""Read-only discovery of project artifacts (runs, zoo output, files)."""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

RUN_PATTERN = re.compile(r"^run_\d{8}-\d{6}$")

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
}


def load_json(path) -> Any | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_text(path, limit: int = 200_000) -> tuple[str, int]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", 0
    return text[:limit], len(text)


def rel_path(root, path) -> str:
    return os.path.relpath(str(path), str(root)).replace("\\", "/")


def safe_target(root, rel: str = "") -> Path:
    """Resolve ``rel`` under ``root`` and refuse anything that escapes it."""
    base = Path(root).resolve()
    cleaned = (rel or "").replace("\\", "/").lstrip("/")
    candidate = (base / cleaned).resolve()
    base_s = os.path.normcase(str(base))
    cand_s = os.path.normcase(str(candidate))
    if cand_s != base_s and not cand_s.startswith(base_s + os.sep):
        raise ValueError("path escapes project root")
    return candidate


def is_hidden(name: str) -> bool:
    return name.startswith(".") or name in SKIP_DIRS or name.endswith(".egg-info")


def list_entries(root, rel: str = ""):
    target = safe_target(root, rel)
    if not target.is_dir():
        raise ValueError("not a directory")
    entries = []
    for child in target.iterdir():
        if is_hidden(child.name):
            continue
        try:
            stat = child.stat()
        except OSError:
            continue
        is_dir = child.is_dir()
        entries.append(
            {
                "name": child.name,
                "rel": rel_path(root, child),
                "is_dir": is_dir,
                "size": 0 if is_dir else stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime),
                "ext": child.suffix.lower(),
            }
        )
    entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
    return target, entries


def list_runs(root) -> list[dict]:
    runs_dir = Path(root) / "runs"
    if not runs_dir.is_dir():
        return []
    out = []
    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir() or not RUN_PATTERN.match(run_dir.name):
            continue
        metrics = load_json(run_dir / "metrics.json") or {}
        manifest = load_json(run_dir / "manifest.json") or {}
        dataset = manifest.get("dataset") or {}
        candidates = manifest.get("candidates") or {}
        out.append(
            {
                "name": run_dir.name,
                "rel": rel_path(root, run_dir),
                "model": metrics.get("model") or manifest.get("selected_model"),
                "accuracy": metrics.get("accuracy"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "n_test": metrics.get("n_test"),
                "elapsed": manifest.get("elapsed_seconds"),
                "created_at": manifest.get("created_at"),
                "dataset": dataset.get("name"),
                "n_candidates": len(candidates),
            }
        )
    out.sort(key=lambda r: r["name"], reverse=True)
    return out


def latest_run_name(root) -> str | None:
    pointer = Path(root) / "runs" / "LATEST"
    try:
        name = pointer.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        name = ""
    if name and RUN_PATTERN.match(name) and (Path(root) / "runs" / name).is_dir():
        return name
    runs = list_runs(root)
    return runs[0]["name"] if runs else None


def load_run(root, name: str) -> dict:
    run_dir = Path(root) / "runs" / name
    return {
        "name": name,
        "dir": run_dir,
        "metrics": load_json(run_dir / "metrics.json") or {},
        "manifest": load_json(run_dir / "manifest.json") or {},
    }


def zoo_payload(root) -> dict | None:
    return load_json(Path(root) / "ml_zoo" / "output" / "results.json")


def csv_preview(path, max_rows: int = 100, max_scan: int = 20000) -> dict:
    delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    headers: list[str] = []
    rows: list[list[str]] = []
    total = 0
    capped = False
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            try:
                headers = next(reader)
            except StopIteration:
                return {"headers": [], "rows": [], "total": 0, "shown": 0, "capped": False}
            for row in reader:
                total += 1
                if len(rows) < max_rows:
                    rows.append(row)
                if total >= max_scan:
                    capped = True
                    break
    except OSError:
        return {"headers": [], "rows": [], "total": 0, "shown": 0, "capped": False}
    return {
        "headers": headers,
        "rows": rows,
        "total": total,
        "shown": len(rows),
        "capped": capped,
    }


def json_preview(path, limit: int = 200_000) -> str:
    data = load_json(path)
    if data is None:
        return "(file is not valid JSON)"
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return text[:limit]
