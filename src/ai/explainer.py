from __future__ import annotations

from typing import Any, Dict, List, Tuple

from openai import OpenAI

from src.config import OPENAI_API_KEY, OPENAI_MODEL
from src.ml.inference import load_model_bundle


def _top_numeric_signals(feature_snapshot: Dict[str, Any], top_k: int = 4) -> List[Tuple[str, float]]:
    bundle = load_model_bundle()
    stats = bundle.get("feature_stats", {})

    scored = []
    for feature, stat in stats.items():
        value = feature_snapshot.get(feature)
        if value is None:
            continue
        try:
            z_score = abs((float(value) - stat["mean"]) / max(stat["std"], 1e-6))
            scored.append((feature, z_score))
        except (TypeError, ValueError):
            continue

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _build_heuristic_explanation(prediction: Dict[str, Any], evidence: Dict[str, Any]) -> str:
    top_signals = _top_numeric_signals(evidence["feature_snapshot"])
    signal_text = ", ".join([f"{name} (z={score:.2f})" for name, score in top_signals]) or "no strong numeric deviation"

    if prediction["label"] == "anomaly":
        return (
            "Potential threat detected. The traffic pattern deviates from normal baseline behavior, "
            f"especially in: {signal_text}. "
            f"RandomForest attack probability is {evidence['rf_probability']:.2f}, "
            f"and IsolationForest anomaly vote is {evidence['if_prediction']}."
        )

    return (
        "Traffic appears normal. Feature values are close to baseline behavior with "
        f"minor deviation signals: {signal_text}. "
        f"RandomForest attack probability is {evidence['rf_probability']:.2f}."
    )


def _build_prompt(prediction: Dict[str, Any], evidence: Dict[str, Any]) -> str:
    feature_snapshot = evidence["feature_snapshot"]
    top_signals = _top_numeric_signals(feature_snapshot)
    prompt = f"""
You are a cybersecurity SOC analyst.

Model output:
- Label: {prediction['label']}
- Confidence: {prediction['confidence']}
- RandomForest attack probability: {evidence['rf_probability']:.4f}
- IsolationForest anomaly vote: {evidence['if_prediction']}
- IsolationForest score: {evidence['if_score']:.4f}

Most abnormal numeric signals: {top_signals}
Raw log snapshot: {feature_snapshot}

Write a concise explanation with:
1) Why this may be benign or malicious
2) Most likely threat type (e.g., DoS, probe, normal burst)
3) Immediate analyst action
Keep under 90 words.
"""
    return prompt.strip()


def generate_explanation(prediction: Dict[str, Any], evidence: Dict[str, Any]) -> str:
    if not OPENAI_API_KEY:
        return _build_heuristic_explanation(prediction, evidence)

    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=_build_prompt(prediction, evidence),
            temperature=0.2,
            max_output_tokens=160,
        )
        if response.output_text:
            return response.output_text.strip()
    except Exception:
        pass

    return _build_heuristic_explanation(prediction, evidence)
