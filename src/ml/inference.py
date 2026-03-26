from __future__ import annotations

from functools import lru_cache
from typing import Dict, Any, Tuple

import joblib
import pandas as pd

from src.config import MODEL_PATH


@lru_cache(maxsize=1)
def load_model_bundle() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}. Run training first.")
    return joblib.load(MODEL_PATH)


def _align_input_to_schema(log: Dict[str, Any], schema: Dict[str, Any]) -> pd.DataFrame:
    expected_columns = schema["numeric_features"] + schema["categorical_features"]
    row = {}
    for column in expected_columns:
        row[column] = log.get(column, 0 if column in schema["numeric_features"] else "unknown")
    return pd.DataFrame([row])


def predict_log(log: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bundle = load_model_bundle()

    input_df = _align_input_to_schema(log, bundle["schema"])
    transformed = bundle["preprocessor"].transform(input_df)

    rf_probability = float(bundle["random_forest"].predict_proba(transformed)[0][1])
    rf_prediction = int(bundle["random_forest"].predict(transformed)[0])

    if_prediction = 1 if bundle["isolation_forest"].predict(transformed)[0] == -1 else 0
    if_score = float(bundle["isolation_forest"].score_samples(transformed)[0])

    final_prediction = 1 if (rf_prediction == 1 or (if_prediction == 1 and rf_probability > 0.35)) else 0
    confidence = max(rf_probability, 1 - rf_probability)

    evidence = {
        "rf_probability": rf_probability,
        "if_prediction": if_prediction,
        "if_score": if_score,
        "model_vote": {
            "random_forest": rf_prediction,
            "isolation_forest": if_prediction,
        },
        "feature_snapshot": input_df.to_dict(orient="records")[0],
    }

    prediction = {
        "label": "anomaly" if final_prediction == 1 else "normal",
        "anomaly": final_prediction,
        "confidence": round(float(confidence), 4),
    }

    return prediction, evidence
