from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.ai.explainer import generate_explanation
from src.config import DATASET_SOURCE, LIVE_CAPTURE_SECONDS
from src.data.load_dataset import load_dataset_by_source
from src.live_capture.system_traffic import capture_live_network_log, live_capture_supported
from src.ml.inference import load_model_bundle, predict_log


class PredictRequest(BaseModel):
    log: Dict[str, Any] = Field(default_factory=dict)


class LivePredictRequest(BaseModel):
    capture_seconds: float = Field(default=LIVE_CAPTURE_SECONDS, ge=1.0, le=8.0)


app = FastAPI(title="AI Cyber Threat Pattern Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "dataset_source": DATASET_SOURCE}


@app.get("/status")
def status() -> Dict[str, Any]:
    model_loaded = False
    model_dataset_source = "unknown"

    try:
        bundle = load_model_bundle()
        model_loaded = True
        model_dataset_source = bundle.get("dataset_source", "unknown")
    except FileNotFoundError:
        pass

    return {
        "status": "ok",
        "config_dataset_source": DATASET_SOURCE,
        "model_loaded": model_loaded,
        "training_dataset_source": model_dataset_source,
        "live_capture_supported": live_capture_supported(),
    }


@app.get("/model-metrics")
def model_metrics() -> Dict[str, Any]:
    bundle = load_model_bundle()
    return {
        "training_dataset_source": bundle.get("dataset_source", "unknown"),
        "metrics": bundle.get("metrics", {}),
    }


@app.get("/sample-log")
def sample_log() -> Dict[str, Any]:
    x, _ = load_dataset_by_source(DATASET_SOURCE)
    row = x.sample(1).iloc[0].to_dict()
    return {"log": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}}


@app.post("/predict")
def predict(request: PredictRequest) -> Dict[str, Any]:
    prediction, evidence = predict_log(request.log)
    explanation = generate_explanation(prediction, evidence)
    bundle = load_model_bundle()

    return {
        "training_dataset_source": bundle.get("dataset_source", "unknown"),
        "input_source": "dataset_sample",
        "prediction": prediction,
        "explanation": explanation,
        "evidence": {
            "rf_probability": evidence["rf_probability"],
            "if_prediction": evidence["if_prediction"],
            "if_score": evidence["if_score"],
            "model_vote": evidence["model_vote"],
        },
    }


@app.post("/predict-live")
def predict_live(request: LivePredictRequest) -> Dict[str, Any]:
    bundle = load_model_bundle()

    try:
        live_log, capture_meta = capture_live_network_log(request.capture_seconds)
        input_source = "connected_network"
    except Exception as error:
        fallback_df, _ = load_dataset_by_source(DATASET_SOURCE)
        fallback_log = fallback_df.sample(1).iloc[0].to_dict()
        live_log = {k: (v.item() if hasattr(v, "item") else v) for k, v in fallback_log.items()}
        capture_meta = {
            "source": "fallback_dataset_sample",
            "supported": False,
            "error": str(error),
            "capture_seconds": request.capture_seconds,
        }
        input_source = "fallback_sample"

    prediction, evidence = predict_log(live_log)
    explanation = generate_explanation(prediction, evidence)

    return {
        "training_dataset_source": bundle.get("dataset_source", "unknown"),
        "input_source": input_source,
        "capture": capture_meta,
        "prediction": prediction,
        "explanation": explanation,
        "evidence": {
            "rf_probability": evidence["rf_probability"],
            "if_prediction": evidence["if_prediction"],
            "if_score": evidence["if_score"],
            "model_vote": evidence["model_vote"],
        },
    }
