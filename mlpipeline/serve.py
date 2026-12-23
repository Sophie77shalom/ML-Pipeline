from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class PredictRequest(BaseModel):
    instances: list[dict[str, float]]


def create_app(model_path: str | Path) -> FastAPI:
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    feature_names = list(bundle["feature_names"])

    app = FastAPI(title="ML Pipeline Inference API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metadata")
    def metadata() -> dict:
        return {
            "model_name": bundle.get("model_name"),
            "trained_at": bundle.get("trained_at"),
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "classes": [str(c) for c in pipeline.classes_],
            "class_names": bundle.get("class_names", [str(c) for c in pipeline.classes_]),
            "test_metrics": bundle.get("metrics"),
        }

    @app.post("/predict")
    def predict(request: PredictRequest) -> dict:
        if not request.instances:
            raise HTTPException(status_code=400, detail="instances must not be empty")

        rows = []
        feature_set = set(feature_names)
        for index, instance in enumerate(request.instances):
            missing = [f for f in feature_names if f not in instance]
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"instance {index} is missing features: {missing}",
                )
            unknown = sorted(set(instance) - feature_set)
            if unknown:
                raise HTTPException(
                    status_code=422,
                    detail=f"instance {index} has unknown features: {unknown}",
                )
            rows.append({feature: instance[feature] for feature in feature_names})

        frame = pd.DataFrame(rows, columns=feature_names)
        try:
            predictions = pipeline.predict(frame)
            probabilities = pipeline.predict_proba(frame)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"invalid input: {exc}") from exc

        return {
            "predictions": [
                p.item() if hasattr(p, "item") else p for p in predictions
            ],
            "probabilities": probabilities.tolist(),
        }

    return app
