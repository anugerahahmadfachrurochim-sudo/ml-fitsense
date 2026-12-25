"""Unified bilingual inference across every FitSense prediction module."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import (
    BASE_FEATURES,
    MODEL_DIR,
    MODEL_SPECS,
    MODEL_VERSION,
    SUPPORTED_LOCALES,
)
from ..data.features import build_features, supplied_columns
from ..domain.health_screening import screen_health
from ..localization import message, normalize_locale
from .model_registry import IncompatibleModelError
from .models import ALL_FEATURES

PREDICTION_KEYS = {
    "calorie_model": "calories",
    "calorie_nn_model": "caloriesNeural",
    "intensity_model": "intensity",
    "fitness_model": "fitness",
    "cardiovascular_model": "cardiovascularScreening",
    "metabolic_model": "metabolicScreening",
    "symptom_risk_model": "symptomRisk",
}


def _plain(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


@lru_cache(maxsize=1)
def load_default_predictor() -> "ActivityPredictor":
    """Load the repository's registry once, after its compatibility gate."""
    return ActivityPredictor(MODEL_DIR)


class ActivityPredictor:
    """Load the trained registry and produce one combined screening report."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        metadata_path = self.model_dir / "metadata.json"
        if not metadata_path.exists():
            raise IncompatibleModelError(("model_metadata_missing",))
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        declared = self.metadata.get("features")
        if declared is not None and [str(name) for name in declared] != list(
            ALL_FEATURES
        ):
            raise IncompatibleModelError(("incompatible_feature_version",))
        self.models = {}
        for name in MODEL_SPECS:
            path = self.model_dir / f"{name}.joblib"
            if path.exists():
                self.models[name] = joblib.load(path)

    def available_models(self) -> list[str]:
        return sorted(self.models)

    def predict(self, activity: dict, locale: str = "id") -> dict:
        locale = normalize_locale(locale)
        supplied = set(supplied_columns(pd.DataFrame([activity])))
        frame = build_features(pd.DataFrame([activity]))[ALL_FEATURES]

        predictions: dict[str, dict] = {}
        for name, spec in MODEL_SPECS.items():
            key = PREDICTION_KEYS[name]
            model = self.models.get(name)
            if model is None:
                predictions[key] = {"status": "unavailable"}
                continue
            if spec["task"] == "regression":
                value = float(model.predict(frame)[0])
                predictions[key] = {
                    "status": "ok",
                    "value": round(value, 2),
                    **({"unit": "kcal"} if key == "calories" else {}),
                }
            else:
                probabilities = model.predict_proba(frame)[0]
                index = int(np.argmax(probabilities))
                label = str(_plain(model.classes_[index]))
                label_text_key = (
                    f"intensity_{label}"
                    if key == "intensity"
                    else f"risk_{label}"
                    if key == "symptomRisk"
                    else None
                )
                predictions[key] = {
                    "status": "ok",
                    "label": label,
                    **(
                        {"labelText": message(label_text_key, locale)}
                        if label_text_key
                        else {}
                    ),
                    "confidence": round(float(probabilities[index]), 4),
                    "probabilities": {
                        str(_plain(known_label)): round(float(probability), 4)
                        for known_label, probability in zip(
                            model.classes_, probabilities
                        )
                    },
                }
                if key in {"cardiovascularScreening", "metabolicScreening"}:
                    predictions[key]["interpretation"] = message(
                        "high_risk" if label == "1" else "normal_range",
                        locale,
                    )

        screening = screen_health(
            activity, supplied=supplied, locale=locale
        )
        recommendation_keys: list[str] = []
        activity_kind = str(activity.get("activity_kind", "")).strip().lower()
        if activity_kind in {"gym", "strength"}:
            recommendation_keys.append("rec_gym_recovery")
        elif activity_kind in {"fitness", "home_workout", "workout"}:
            recommendation_keys.append("rec_fitness_mix")
        intensity = predictions.get("intensity", {}).get("label")
        if intensity == "high":
            recommendation_keys.append("rec_intensity_high")
        elif intensity == "moderate":
            recommendation_keys.append("rec_intensity_moderate")
        elif intensity == "low":
            recommendation_keys.append("rec_intensity_low")
        if screening.flags.get("bloodPressure") or screening.flags.get(
            "heartRate"
        ):
            recommendation_keys.append("rec_cardio")
        if screening.flags.get("glucose"):
            recommendation_keys.append("rec_metabolic")
        symptom_risk = predictions.get("symptomRisk", {}).get("label")
        if symptom_risk in {"moderate", "high"} or any(
            entry["status"] == "signal"
            for entry in screening.organ_screening.values()
        ):
            recommendation_keys.append("rec_symptoms")
        if float(activity.get("sleep_hours", 7)) < 7:
            recommendation_keys.append("rec_sleep")
        if recommendation_keys or symptom_risk == "high":
            recommendation_keys.append("rec_medical_review")

        return {
            "locale": locale,
            "modelVersion": self.metadata.get("modelVersion", MODEL_VERSION),
            "predictions": predictions,
            "healthScreening": screening.to_report(locale),
            "recommendations": [
                {"key": key, "text": message(key, locale)}
                for key in dict.fromkeys(recommendation_keys)
            ],
            "disclaimer": message("screening_only", locale),
            "disclaimers": {
                code: [
                    message("screening_only", code),
                    message("not_medical_device", code),
                    message("consult", code),
                ]
                for code in SUPPORTED_LOCALES
            },
            "evidence": {
                "suppliedFields": sorted(supplied),
                "missingFields": sorted(set(BASE_FEATURES) - supplied),
                "note": message("insufficient_data", locale)
                if len(supplied) < 5
                else message("high_risk", locale)
                if any(screening.flags.values())
                or any(
                    entry["status"] == "signal"
                    for entry in screening.organ_screening.values()
                )
                else message("normal_range", locale),
            },
        }
