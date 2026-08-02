"""
EnzoLabs ML Gateway  —  one FastAPI service, many models.
Deploy free on Hugging Face Spaces (SDK: Docker) or Render.

Set Space Secret:  ENZO_API_KEY = <long random string>
n8n calls it with header  x-api-key: <same string>
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="EnzoLabs ML Gateway", version="1.0.0")
API_KEY = os.environ.get("ENZO_API_KEY", "dev-key-change-me")
MODEL_DIR = Path(__file__).parent / "models"

_cache: Dict[str, Any] = {}


def load(name: str):
    if name not in _cache:
        path = MODEL_DIR / f"{name}_model.pkl"
        if not path.exists():
            raise HTTPException(404, f"model '{name}' not found")
        _cache[name] = joblib.load(path)
    return _cache[name]


class LeadPayload(BaseModel):
    features: Dict[str, Any] = Field(..., description="raw lead fields")


def check_key(x_api_key: Optional[str]):
    if x_api_key != API_KEY:
        raise HTTPException(401, "invalid or missing x-api-key")


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(_cache.keys())}


@app.post("/predict/lead")
def predict_lead(body: LeadPayload, x_api_key: str = Header(None)):
    check_key(x_api_key)
    bundle = load("lead")
    model, cols = bundle["model"], bundle["feature_names"]

    # Build a single-row frame in the EXACT training column order.
    # Missing keys become NaN -> the pipeline's imputer handles them.
    # This is the guard that stops silent feature drift.
    row = {c: body.features.get(c, np.nan) for c in cols}
    X = pd.DataFrame([row], columns=cols)

    proba = float(model.predict_proba(X)[0][1])
    th = bundle["thresholds"]
    tier = "Hot" if proba >= th["hot"] else ("Warm" if proba >= th["warm"] else "Cold")

    # Explanation: which one-hot features fired, weighted by their coefficient
    drivers: List[Dict[str, Any]] = []
    try:
        base = bundle["explainer_pipeline"]
        names = base.named_steps["pre"].get_feature_names_out()
        coefs = base.named_steps["clf"].coef_[0]
        vals = base.named_steps["pre"].transform(X)[0]
        contrib = vals * coefs
        for i in np.argsort(np.abs(contrib))[::-1][:5]:
            drivers.append({
                "feature": str(names[i]),
                "contribution": round(float(contrib[i]), 4),
                "direction": "increases" if contrib[i] > 0 else "decreases",
            })
    except Exception as e:                       # never let explainability
        drivers = [{"error": f"unavailable: {e}"}]   # break a prediction

    return {
        "model": "lead",
        "version": bundle.get("version", "unknown"),
        "conversion_probability": round(proba, 4),
        "ml_score": round(proba * 100, 1),
        "ml_tier": tier,
        "thresholds": th,
        "top_drivers": drivers,
    }


@app.post("/predict/{model_name}")
def predict_generic(model_name: str, body: LeadPayload,
                    x_api_key: str = Header(None)):
    """Room for churn / fraud / resume models in projects 2, 4 and 7."""
    check_key(x_api_key)
    bundle = load(model_name)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    cols = bundle.get("feature_names") if isinstance(bundle, dict) else None
    X = pd.DataFrame([{c: body.features.get(c, np.nan) for c in cols}],
                     columns=cols) if cols else pd.DataFrame([body.features])
    proba = float(model.predict_proba(X)[0][1])
    return {"model": model_name, "probability": round(proba, 4)}
