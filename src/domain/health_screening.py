"""Educational, data-driven health screening shared by the ML service.

This module never diagnoses disease and never claims to examine an organ. It
only turns measurements and reported symptoms into review signals, and it
says which inputs were actually supplied.

Two interfaces are served from the same result:

- ``to_dict(locale)`` keeps the legacy service envelope
  (``{"result": ..., "warnings": ...}``) used by ``service.py``.
- ``to_report(locale)`` returns the flat, bilingual screening report used by
  the model registry inference path.
"""

from dataclasses import dataclass, field
from datetime import datetime

from ..data.data_quality import assess_observation_quality
from ..localization import message

# Field -> (minimum, maximum) plausibility range. Shared with the observation
# schema so ML, backend, and mobile agree on what is a valid measurement.
SUPPORTED_RANGES: dict[str, tuple[float, float]] = {
    "height_cm": (80, 250),
    "body_weight_kg": (10, 400),
    "waist_cm": (30, 250),
    "body_fat_percent": (1, 75),
    "age_years": (0, 120),
    "heart_rate": (20, 250),
    "average_heart_rate": (20, 250),
    "resting_heart_rate": (20, 200),
    "pulse_rate_bpm": (20, 250),
    "heart_rate_variability_ms": (0, 500),
    "systolic_bp": (40, 300),
    "diastolic_bp": (20, 200),
    "spo2_percent": (50, 100),
    "body_temperature_c": (30, 45),
    "fasting_glucose_mg_dl": (20, 700),
    "hba1c_percent": (3, 20),
    "total_cholesterol_mg_dl": (50, 800),
    "hemoglobin_g_dl": (2, 25),
    "sleep_hours": (0, 24),
    "duration_minutes": (0, 24 * 60),
    "distance_km": (0, 1000),
    "calories": (0, 20000),
}

# Canonical symptom catalog. ``system`` groups the symptom, ``red_flag`` marks
# symptoms that must always trigger an emergency recommendation, and labels
# are bilingual. Aliases are accepted on input but never emitted.
SYMPTOM_CATALOG: dict[str, dict] = {
    "fever": {"system": "immune", "red_flag": False, "label": {"id": "Demam", "en": "Fever"}},
    "fatigue": {"system": "general", "red_flag": False, "label": {"id": "Kelelahan", "en": "Fatigue"}},
    "headache": {"system": "neurological", "red_flag": False, "label": {"id": "Sakit kepala", "en": "Headache"}},
    "dizziness": {"system": "neurological", "red_flag": False, "label": {"id": "Pusing", "en": "Dizziness"}},
    "confusion": {"system": "neurological", "red_flag": True, "label": {"id": "Kebingungan", "en": "Confusion"}},
    "seizure": {"system": "neurological", "red_flag": True, "label": {"id": "Kejang", "en": "Seizure"}},
    "slurred_speech": {"system": "neurological", "red_flag": True, "label": {"id": "Bicara pelo", "en": "Slurred speech"}},
    "vision_changes": {"system": "neurological", "red_flag": False, "label": {"id": "Perubahan penglihatan", "en": "Vision changes"}},
    "numbness": {"system": "neurological", "red_flag": False, "label": {"id": "Kesemutan / mati rasa", "en": "Numbness"}},
    "chest_pain": {"system": "cardiovascular", "red_flag": True, "label": {"id": "Nyeri dada", "en": "Chest pain"}},
    "palpitations": {"system": "cardiovascular", "red_flag": False, "label": {"id": "Jantung berdebar", "en": "Palpitations"}},
    "fainting": {"system": "cardiovascular", "red_flag": True, "label": {"id": "Pingsan", "en": "Fainting"}},
    "shortness_of_breath": {"system": "respiratory", "red_flag": True, "label": {"id": "Sesak napas", "en": "Shortness of breath"}},
    "cough": {"system": "respiratory", "red_flag": False, "label": {"id": "Batuk", "en": "Cough"}},
    "sore_throat": {"system": "respiratory", "red_flag": False, "label": {"id": "Sakit tenggorokan", "en": "Sore throat"}},
    "runny_nose": {"system": "respiratory", "red_flag": False, "label": {"id": "Hidung berair", "en": "Runny nose"}},
    "wheezing": {"system": "respiratory", "red_flag": False, "label": {"id": "Mengi", "en": "Wheezing"}},
    "nausea": {"system": "digestive", "red_flag": False, "label": {"id": "Mual", "en": "Nausea"}},
    "vomiting": {"system": "digestive", "red_flag": False, "label": {"id": "Muntah", "en": "Vomiting"}},
    "diarrhea": {"system": "digestive", "red_flag": False, "label": {"id": "Diare", "en": "Diarrhea"}},
    "constipation": {"system": "digestive", "red_flag": False, "label": {"id": "Sembelit", "en": "Constipation"}},
    "abdominal_pain": {"system": "digestive", "red_flag": False, "label": {"id": "Nyeri perut", "en": "Abdominal pain"}},
    "joint_pain": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Nyeri sendi", "en": "Joint pain"}},
    "back_pain": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Nyeri punggung", "en": "Back pain"}},
    "muscle_weakness": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Kelemahan otot", "en": "Muscle weakness"}},
    "rash": {"system": "skin", "red_flag": False, "label": {"id": "Ruam kulit", "en": "Rash"}},
    "itching": {"system": "skin", "red_flag": False, "label": {"id": "Gatal", "en": "Itching"}},
    "burning_urination": {"system": "urinary", "red_flag": False, "label": {"id": "Nyeri saat kencing", "en": "Burning urination"}},
    "frequent_urination": {"system": "urinary", "red_flag": False, "label": {"id": "Sering kencing", "en": "Frequent urination"}},
    "thirst_excess": {"system": "endocrine", "red_flag": False, "label": {"id": "Haus berlebihan", "en": "Excessive thirst"}},
    "weight_loss": {"system": "endocrine", "red_flag": False, "label": {"id": "Turun berat badan", "en": "Weight loss"}},
    "slow_healing": {"system": "endocrine", "red_flag": False, "label": {"id": "Luka sulit sembuh", "en": "Slow healing"}},
    "anxiety": {"system": "mental_health", "red_flag": False, "label": {"id": "Cemas", "en": "Anxiety"}},
    "insomnia": {"system": "mental_health", "red_flag": False, "label": {"id": "Susah tidur", "en": "Insomnia"}},
    "swelling": {"system": "renal", "red_flag": False, "label": {"id": "Bengkak", "en": "Swelling"}},
}

SYMPTOM_ALIASES = {
    "excessive_thirst": "thirst_excess",
    "leg_swelling": "swelling",
}

ORGAN_SYSTEMS: dict[str, dict[str, tuple[str, ...]]] = {
    "cardiovascular": {
        "symptoms": ("chest_pain", "palpitations", "fainting"),
        "measurements": (
            "systolic_bp", "diastolic_bp", "resting_heart_rate",
            "average_heart_rate", "pulse_rate_bpm", "heart_rate_variability_ms",
        ),
    },
    "respiratory": {
        "symptoms": ("shortness_of_breath", "cough", "wheezing"),
        "measurements": ("spo2_percent",),
    },
    "metabolic": {
        "symptoms": ("thirst_excess", "frequent_urination", "fatigue"),
        "measurements": (
            "fasting_glucose_mg_dl", "hba1c_percent", "body_weight_kg",
            "height_cm", "waist_cm",
        ),
    },
    "neurological": {
        "symptoms": ("headache", "dizziness", "slurred_speech", "seizure"),
        "measurements": (),
    },
    "digestive": {
        "symptoms": ("abdominal_pain", "nausea", "vomiting", "diarrhea"),
        "measurements": (),
    },
    "musculoskeletal": {
        "symptoms": ("joint_pain", "back_pain", "muscle_weakness"),
        "measurements": ("activity_kind", "duration_minutes"),
    },
    "renal": {
        "symptoms": ("swelling",),
        "measurements": ("systolic_bp", "diastolic_bp"),
    },
    "endocrine": {
        "symptoms": ("fatigue", "thirst_excess", "frequent_urination"),
        "measurements": ("hba1c_percent", "heart_rate_variability_ms"),
    },
    "hematologic": {
        "symptoms": ("fatigue",),
        "measurements": ("hemoglobin_g_dl",),
    },
    "immune": {
        "symptoms": ("fever",),
        "measurements": ("body_temperature_c",),
    },
    "mental_health": {
        "symptoms": ("fatigue", "dizziness", "anxiety", "insomnia"),
        "measurements": ("sleep_hours",),
    },
}

BMI_CATEGORIES = {
    "underweight": (0.0, 18.5),
    "ideal": (18.5, 25.0),
    "overweight": (25.0, 30.0),
    "obese": (30.0, 100.0),
}


def bmi_category(bmi: float) -> str:
    for key, (low, high) in BMI_CATEGORIES.items():
        if low <= bmi < high:
            return key
    return "obese"


@dataclass(frozen=True)
class HealthScreening:
    # Legacy service contract.
    status: str
    confidence: float
    data_quality: str
    limitation_keys: tuple[str, ...]
    explanation_keys: tuple[str, ...]
    safety_flag_keys: tuple[str, ...]
    # Detailed screening report.
    bmi: float
    bmi_category: str
    ideal_weight_min_kg: float
    ideal_weight_max_kg: float
    height_reference_cm: float
    flags: dict[str, bool] = field(default_factory=dict)
    organ_screening: dict[str, dict] = field(default_factory=dict)
    evidence: tuple[str, ...] = field(default_factory=tuple)
    symptom_risk: str = "unknown"
    warning_keys: tuple[str, ...] = field(default_factory=tuple)

    def _report(self, locale: str) -> dict:
        return {
            "bmi": round(self.bmi, 2),
            "bmiCategory": self.bmi_category,
            "bmiCategoryLabel": message(f"bmi_{self.bmi_category}", locale),
            "heightReferenceCm": round(self.height_reference_cm, 1),
            "idealWeightKg": {
                "min": round(self.ideal_weight_min_kg, 1),
                "max": round(self.ideal_weight_max_kg, 1),
            },
            "symptomRisk": self.symptom_risk,
            "vitalFlags": self.flags,
            "organSystems": {
                system: {
                    "status": entry["status"],
                    "statusLabel": message(f"status_{entry['status']}", locale),
                    "evidence": entry["evidence"],
                    "note": message("organ_inferred", locale),
                }
                for system, entry in self.organ_screening.items()
            },
            "evidence": list(self.evidence),
            "screeningOnly": True,
        }

    def to_report(self, locale: str = "id") -> dict:
        """Flat bilingual report used by the model registry inference path."""
        return {
            **self._report(locale),
            "status": self.status,
            "confidence": self.confidence,
            "dataQuality": self.data_quality,
            "limitationKeys": list(self.limitation_keys),
            "explanationKeys": list(self.explanation_keys),
            "safetyFlagKeys": list(self.safety_flag_keys),
            "warnings": [message(key, locale) for key in self.warning_keys],
        }

    def to_dict(self, locale: str = "id") -> dict:
        """Legacy envelope consumed by ``service.py``."""
        return {
            "result": self._report(locale),
            "warnings": [message(key, locale) for key in self.warning_keys],
        }


def _normalized_symptoms(activity: dict, supplied: set[str]) -> set[str]:
    raw = activity.get("symptoms")
    found: set[str] = set()
    if isinstance(raw, (list, tuple, set)):
        found.update(str(item).strip().lower() for item in raw)
    elif isinstance(raw, dict):
        found.update(
            str(key).strip().lower() for key, value in raw.items() if value
        )
    for symptom_id in SYMPTOM_CATALOG:
        if int(activity.get(symptom_id, 0) or 0) == 1:
            found.add(symptom_id)
    for alias, canonical in SYMPTOM_ALIASES.items():
        if int(activity.get(alias, 0) or 0) == 1 or alias in found:
            found.add(canonical)
            found.discard(alias)
    return {item for item in found if item in SYMPTOM_CATALOG}


def _measurement_signal(name: str, value: float, activity: dict) -> bool:
    if name == "systolic_bp":
        return value >= 140
    if name == "diastolic_bp":
        return value >= 90
    if name == "resting_heart_rate":
        return value >= 100
    if name == "average_heart_rate":
        return value >= 190
    if name == "pulse_rate_bpm":
        return value >= 100
    if name == "heart_rate_variability_ms":
        return value < 20
    if name == "spo2_percent":
        return value < 92
    if name == "fasting_glucose_mg_dl":
        return value >= 126
    if name == "hba1c_percent":
        return value >= 6.5
    if name == "body_temperature_c":
        return value >= 38
    if name == "hemoglobin_g_dl":
        sex = str(activity.get("sex", "other"))
        return value < (13.0 if sex == "male" else 12.0)
    if name == "sleep_hours":
        return value < 6
    return False


def screen_health(
    activity: dict,
    supplied: set[str] | None = None,
    locale: str = "id",
    profile: dict | None = None,
    now: datetime | None = None,
) -> HealthScreening:
    supplied = set(supplied if supplied is not None else activity.keys())
    symptoms = _normalized_symptoms(activity, supplied)
    supplied = supplied | symptoms

    height_cm = float(activity.get("height_cm", 168) or 168)
    weight_kg = float(activity.get("body_weight_kg", 65) or 65)
    height_m = max(height_cm, 50) / 100
    bmi = weight_kg / (height_m * height_m)

    quality = assess_observation_quality(activity, now=now)
    if not supplied:
        status = "insufficient_data"
        confidence = 0.0
    elif quality.stale:
        status = "stale"
        confidence = 0.35
    else:
        status = "ok"
        confidence = min(0.9, 0.35 + len(supplied) * 0.04)
    if profile and profile.get("profile") not in (None, "general"):
        confidence = round(max(0.0, confidence - 0.05), 2)

    flags = {
        "bloodPressure": (
            float(activity.get("systolic_bp", 0) or 0) >= 140
            or float(activity.get("diastolic_bp", 0) or 0) >= 90
        )
        if {"systolic_bp", "diastolic_bp"} & supplied
        else False,
        "heartRate": (
            float(activity.get("resting_heart_rate", 0) or 0) >= 100
            or float(activity.get("pulse_rate_bpm", 0) or 0) >= 100
        )
        if {"resting_heart_rate", "pulse_rate_bpm"} & supplied
        else False,
        "glucose": (
            float(activity.get("fasting_glucose_mg_dl", 0) or 0) >= 126
            or float(activity.get("hba1c_percent", 0) or 0) >= 6.5
        )
        if {"fasting_glucose_mg_dl", "hba1c_percent"} & supplied
        else False,
        "oxygen": (
            float(activity.get("spo2_percent", 100) or 100) < 92
        )
        if "spo2_percent" in supplied
        else False,
        "temperature": (
            float(activity.get("body_temperature_c", 0) or 0) >= 38
        )
        if "body_temperature_c" in supplied
        else False,
        "bmi": bmi >= 30 or bmi < 18.5,
    }

    organ_screening: dict[str, dict] = {}
    evidence: list[str] = []
    for system, spec in ORGAN_SYSTEMS.items():
        observed: list[str] = []
        has_input = False
        for symptom in spec["symptoms"]:
            if symptom in supplied:
                has_input = True
                if symptom in symptoms:
                    observed.append(symptom)
        for measurement in spec["measurements"]:
            if measurement in supplied:
                has_input = True
                value = activity.get(measurement)
                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ) and _measurement_signal(measurement, float(value), activity):
                    observed.append(measurement)
        if observed:
            organ_status = "signal"
            evidence.extend(observed)
        elif has_input:
            organ_status = "reference"
        else:
            organ_status = "insufficient"
        organ_screening[system] = {
            "status": organ_status,
            "evidence": observed,
        }

    red_flags = sorted(
        symptom for symptom in symptoms
        if SYMPTOM_CATALOG[symptom]["red_flag"]
    )
    symptom_risk = (
        "emergency"
        if red_flags
        else "high"
        if len(symptoms) >= 3
        else "moderate"
        if symptoms
        else "low"
    )

    safety_flags: list[str] = []
    if red_flags:
        safety_flags.append("safety_emergency_red_flag")
    if flags["bloodPressure"]:
        safety_flags.append("safety_high_blood_pressure")
    if flags["oxygen"]:
        safety_flags.append("safety_low_oxygen")
    if flags["temperature"]:
        safety_flags.append("safety_fever")

    warning_keys = ["screening_only", "organ_inferred", "consult"]
    if red_flags:
        warning_keys.append("emergency")
    if quality.quality == "insufficient":
        warning_keys.append("insufficient_data")

    limitation_keys = [
        "limitation_screening_not_diagnosis",
        "limitation_user_supplied_data",
        "limitation_organ_inferred",
    ]
    explanation_keys = ["explanation_deterministic_screening"]

    return HealthScreening(
        status=status,
        confidence=round(confidence, 2),
        data_quality=quality.quality,
        limitation_keys=tuple(limitation_keys),
        explanation_keys=tuple(explanation_keys),
        safety_flag_keys=tuple(dict.fromkeys(safety_flags)),
        bmi=bmi,
        bmi_category=bmi_category(bmi),
        ideal_weight_min_kg=18.5 * height_m * height_m,
        ideal_weight_max_kg=24.9 * height_m * height_m,
        height_reference_cm=height_cm,
        flags=flags,
        organ_screening=organ_screening,
        evidence=tuple(dict.fromkeys(evidence)),
        symptom_risk=symptom_risk,
        warning_keys=tuple(dict.fromkeys(warning_keys)),
    )
