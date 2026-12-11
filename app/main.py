"""FastAPI backend for Soil Quality Assessment & Fertility Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.preprocess import build_single_sample_dataframe

MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = PROJECT_ROOT / "app" / "static"

app = FastAPI(
    title="Intelligent Soil Quality & Fertility Prediction API",
    description="Classical ML + Unsupervised K-Means/PCA Soil Assessment Demo",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_artifacts() -> dict[str, Any]:
    """Load serialized models, scaler, encoder, and feature metadata."""
    metadata = json.loads((MODELS_DIR / "feature_names.json").read_text(encoding="utf-8"))
    return {
        "best_model": joblib.load(MODELS_DIR / "best_model.joblib"),
        "scaler": joblib.load(MODELS_DIR / "scaler.joblib"),
        "label_encoder": joblib.load(MODELS_DIR / "label_encoder.joblib"),
        "kmeans_model": joblib.load(MODELS_DIR / "kmeans_model.joblib"),
        "pca_model": joblib.load(MODELS_DIR / "pca_model.joblib"),
        "metadata": metadata,
    }


ARTIFACTS = load_artifacts()


class SoilSampleInput(BaseModel):
    """Input schema matching the trained soil fertility model features."""

    pH_CaCl2: float = Field(5.8, description="Soil pH measured in CaCl2")
    pH_H2O: float = Field(6.3, description="Soil pH measured in H2O")
    EC: float = Field(14.0, ge=0.0, description="Electrical Conductivity (mS/m)")
    OC: float = Field(21.8, ge=0.0, description="Organic Carbon (g/kg)")
    CaCO3: float = Field(5.0, ge=0.0, description="Calcium Carbonate (g/kg)")
    P: float = Field(19.0, ge=0.0, description="Phosphorus (mg/kg)")
    N: float = Field(2.0, ge=0.0, description="Total Nitrogen (g/kg)")
    K: float = Field(152.7, ge=0.0, description="Extractable Potassium (mg/kg)")
    Elev: float = Field(261.0, description="Elevation (m)")
    LC0_Desc: str = Field("Cropland", description="Primary land cover class")


SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "label": "Acidic Woodland (Low Fertility)",
        "values": {
            "pH_CaCl2": 4.0,
            "pH_H2O": 4.7,
            "EC": 12.0,
            "OC": 68.0,
            "CaCO3": 2.0,
            "P": 18.0,
            "N": 3.8,
            "K": 110.0,
            "Elev": 520.0,
            "LC0_Desc": "Woodland",
        },
    },
    "moderate": {
        "label": "Temperate Grassland (Moderate Fertility)",
        "values": {
            "pH_CaCl2": 5.9,
            "pH_H2O": 6.4,
            "EC": 17.5,
            "OC": 32.0,
            "CaCO3": 10.0,
            "P": 31.0,
            "N": 2.9,
            "K": 195.0,
            "Elev": 310.0,
            "LC0_Desc": "Grassland",
        },
    },
    "high": {
        "label": "Calcareous Cropland (High Fertility)",
        "values": {
            "pH_CaCl2": 7.4,
            "pH_H2O": 7.9,
            "EC": 26.0,
            "OC": 22.0,
            "CaCO3": 180.0,
            "P": 25.0,
            "N": 2.1,
            "K": 310.0,
            "Elev": 190.0,
            "LC0_Desc": "Cropland",
        },
    },
}


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-page soil prediction web interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/schema")
async def get_schema() -> dict[str, Any]:
    """Return dynamic feature metadata, defaults, and demo presets."""
    meta = ARTIFACTS["metadata"]
    return {
        "numerical_features": meta["numerical_features"],
        "categorical_features": meta["categorical_features"],
        "categorical_categories": meta["categorical_categories"],
        "medians": meta["medians"],
        "modes": meta["modes"],
        "feature_descriptions": meta["feature_descriptions"],
        "class_mapping": meta["class_mapping"],
        "cluster_tier_map": meta["cluster_tier_map"],
        "presets": SAMPLE_PRESETS,
    }


@app.post("/predict")
async def predict_soil(sample: SoilSampleInput) -> dict[str, Any]:
    """Predict soil fertility class, probabilities, quality cluster, and top 3 contributors."""
    try:
        meta = ARTIFACTS["metadata"]
        scaler = ARTIFACTS["scaler"]
        model = ARTIFACTS["best_model"]
        kmeans = ARTIFACTS["kmeans_model"]
        pca = ARTIFACTS["pca_model"]

        payload = sample.model_dump()
        X_df = build_single_sample_dataframe(payload, meta)
        X_scaled = scaler.transform(X_df)

        pred_idx = int(model.predict(X_scaled)[0])
        class_mapping: dict[str, str] = meta["class_mapping"]
        predicted_label = class_mapping.get(str(pred_idx), f"Class {pred_idx}")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)[0]
            class_probabilities = {
                class_mapping.get(str(i), f"Class {i}"): round(float(p), 4)
                for i, p in enumerate(probs)
            }
        else:
            class_probabilities = {predicted_label: 1.0}

        cluster_id = int(kmeans.predict(X_scaled)[0])
        cluster_tier = meta["cluster_tier_map"].get(str(cluster_id), f"Cluster {cluster_id}")
        pca_coords = pca.transform(X_scaled)[0]

        # Top 3 contributing parameters combining global model feature_importances_ and sample |z-score|
        feature_names: list[str] = meta["feature_names"]
        num_set = set(meta["numerical_features"])
        if hasattr(model, "feature_importances_"):
            raw_imp = np.asarray(model.feature_importances_, dtype=float)
            norm_imp = raw_imp / (raw_imp.sum() if raw_imp.sum() > 0 else 1.0)
        else:
            norm_imp = np.full(len(feature_names), 1.0 / len(feature_names))

        contributors = []
        for idx, fname in enumerate(feature_names):
            if fname not in num_set:
                continue
            z_val = float(X_scaled[0, idx])
            imp = float(norm_imp[idx])
            score = imp * (1.0 + abs(z_val))
            contributors.append(
                {
                    "feature": fname,
                    "label": meta["feature_descriptions"].get(fname, {}).get("label", fname),
                    "input_value": round(float(payload[fname]), 3),
                    "training_median": round(float(meta["medians"][fname]), 3),
                    "z_score": round(z_val, 3),
                    "model_importance_pct": round(imp * 100.0, 2),
                    "contribution_score": round(score, 4),
                }
            )
        contributors.sort(key=lambda item: item["contribution_score"], reverse=True)

        return {
            "predicted_class": pred_idx,
            "predicted_label": predicted_label,
            "class_probabilities": class_probabilities,
            "cluster_id": cluster_id,
            "cluster_tier": cluster_tier,
            "pca_coordinates": {
                "PC1": round(float(pca_coords[0]), 4),
                "PC2": round(float(pca_coords[1]), 4),
            },
            "top_contributing_parameters": contributors[:3],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
