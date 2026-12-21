"""Unified ML/rules prediction facade with safe abstention.

Returns one camelCase envelope for the API: the deterministic baseline always
present, the trained-model report merged in when a predictor is supplied.
"""

from ..domain.fitness_rules import classify_activity


def predict_activity(observation: dict, model=None, locale: str = "id") -> dict:
    baseline = classify_activity(observation).to_dict()
    envelope = {
        "locale": locale,
        "status": baseline["status"],
        "confidence": 0.55 if baseline["status"] == "ok" else 0.0,
        "dataQuality": baseline["dataQuality"],
        "sources": [observation.get("source")] if observation.get("source") else [],
        "modelVersion": None,
        "ruleVersion": "fitness-rules-v1",
        "explanationKeys": baseline["explanationKeys"],
        "limitationKeys": baseline["limitationKeys"],
        "safetyFlagKeys": [],
        "baseline": baseline,
    }
    if model is None:
        return envelope
    report = model.predict(observation, locale=locale)
    return {
        **envelope,
        "status": "ok",
        "confidence": 0.7,
        "modelVersion": report.get("modelVersion"),
        "predictions": report.get("predictions", {}),
        "healthScreening": report.get("healthScreening", {}),
        "recommendations": report.get("recommendations", []),
        "disclaimer": report.get("disclaimer"),
        "disclaimers": report.get("disclaimers", {}),
        "evidence": report.get("evidence", {}),
    }
