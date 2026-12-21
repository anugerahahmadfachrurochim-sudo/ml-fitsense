"""Unified ML/rules prediction facade with safe abstention."""

from ..domain.fitness_rules import classify_activity


def predict_activity(observation: dict, model=None) -> dict:
    baseline = classify_activity(observation).to_dict()
    if model is None:
        return {
            "result": baseline,
            "status": baseline["status"],
            "confidence": 0.55 if baseline["status"] == "ok" else 0.0,
            "data_quality": baseline["dataQuality"],
            "sources": [observation.get("source")] if observation.get("source") else [],
            "model_version": None,
            "rule_version": "fitness-rules-v1",
            "explanation_keys": baseline["explanationKeys"],
            "limitation_keys": baseline["limitationKeys"],
            "safety_flag_keys": (),
        }
    return {
        "result": model.predict(observation),
        "status": "ok",
        "confidence": 0.7,
        "data_quality": baseline["dataQuality"],
        "sources": [observation.get("source")] if observation.get("source") else [],
        "model_version": getattr(model, "version", "unknown"),
        "rule_version": "fitness-rules-v1",
        "explanation_keys": ("model_prediction",),
        "limitation_keys": ("fitness_signal_not_medical_diagnosis",),
        "safety_flag_keys": (),
    }
