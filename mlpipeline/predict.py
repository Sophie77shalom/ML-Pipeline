from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def predict_csv(model_path: str | Path, input_path: str | Path, output_path: str | Path | None = None) -> Path:
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    feature_names = list(bundle["feature_names"])

    frame = pd.read_csv(input_path)
    missing = [f for f in feature_names if f not in frame.columns]
    if missing:
        raise ValueError(f"Input is missing feature columns: {missing}")

    features = frame[feature_names]
    frame = frame.copy()
    frame["prediction"] = pipeline.predict(features)
    frame["confidence"] = pipeline.predict_proba(features).max(axis=1)

    out = (
        Path(output_path)
        if output_path
        else Path(input_path).with_name(f"{Path(input_path).stem}_predictions.csv")
    )
    frame.to_csv(out, index=False)
    return out
