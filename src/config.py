"""Shared configuration for the FitSense activity and health ML pipeline."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env without overriding real env."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_env_file(ROOT / ".env")

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
PREDICTION_LOG = ROOT / "logs" / "predictions.jsonl"

# Shared secret with the backend. Empty means the API stays open (internal
# deployment); when set, every prediction route requires the x-api-key header.
API_KEY = os.getenv("FITSENSE_ML_API_KEY", "")

SUPPORTED_LOCALES = ("id", "en")
DEFAULT_LOCALE = "id"

SPORTS = (
    "fitness",
    "gym",
    "home_workout",
    "jogging",
    "running",
    "cycling",
    "walking",
)

# Every activity id the mobile client can send, including the ones that only
# differ by setting or that the rules cannot score yet.
ACTIVITY_KINDS = (
    *SPORTS,
    "outdoor_walking",
    "outdoor_running",
    "nordic_walking",
    "hiking",
    "road_cycling",
    "mountain_biking",
    "indoor_walking",
    "indoor_running",
    "elliptical",
    "stair_stepper",
    "workout",
    "swimming",
    "strength",
    "yoga",
    "other",
)

# Wire ids that map onto a scorable sport for the intensity baseline.
ACTIVITY_ALIASES = {
    "outdoor_walking": "walking",
    "outdoor_running": "running",
    "nordic_walking": "walking",
    "hiking": "walking",
    "road_cycling": "cycling",
    "mountain_biking": "cycling",
    "indoor_walking": "walking",
    "indoor_running": "running",
    "elliptical": "fitness",
    "stair_stepper": "fitness",
    "workout": "gym",
}

# Every feature the models may consume. Missing values at inference time are
# filled from FEATURE_DEFAULTS; they are never silently treated as measured.
BASE_FEATURES = [
    "activity_kind", "body_weight_kg", "duration_minutes", "distance_km",
    "speed_kmh", "elevation_gain_m", "average_heart_rate", "cadence",
    "resting_heart_rate", "heart_rate_variability_ms", "pulse_rate_bpm",
    "systolic_bp", "diastolic_bp", "spo2_percent", "body_temperature_c",
    "fasting_glucose_mg_dl", "hba1c_percent", "total_cholesterol_mg_dl",
    "hemoglobin_g_dl", "waist_cm", "body_fat_percent", "sleep_hours",
    "age_years", "height_cm", "sex", "smoking_status", "medication_count",
    "symptom_count", "chest_pain", "shortness_of_breath", "dizziness",
    "fatigue", "palpitations", "cough", "fever", "swelling",
    "abdominal_pain", "headache", "joint_pain", "thirst_excess",
    "frequent_urination",
]
FEATURES = BASE_FEATURES

FEATURE_DEFAULTS = {
    "activity_kind": "fitness",
    "body_weight_kg": 65.0,
    "duration_minutes": 30.0,
    "distance_km": 3.0,
    "speed_kmh": 6.0,
    "elevation_gain_m": 10.0,
    "average_heart_rate": 120.0,
    "cadence": 140.0,
    "resting_heart_rate": 70.0,
    "heart_rate_variability_ms": 45.0,
    "pulse_rate_bpm": 80.0,
    "systolic_bp": 120.0,
    "diastolic_bp": 80.0,
    "spo2_percent": 98.0,
    "body_temperature_c": 36.7,
    "fasting_glucose_mg_dl": 90.0,
    "hba1c_percent": 5.2,
    "total_cholesterol_mg_dl": 180.0,
    "hemoglobin_g_dl": 14.0,
    "waist_cm": 80.0,
    "body_fat_percent": 22.0,
    "sleep_hours": 7.0,
    "age_years": 30.0,
    "height_cm": 168.0,
    "sex": "other",
    "smoking_status": "never",
    "medication_count": 0,
    "symptom_count": 0,
    "chest_pain": 0,
    "shortness_of_breath": 0,
    "dizziness": 0,
    "fatigue": 0,
    "palpitations": 0,
    "cough": 0,
    "fever": 0,
    "swelling": 0,
    "abdominal_pain": 0,
    "headache": 0,
    "joint_pain": 0,
    "thirst_excess": 0,
    "frequent_urination": 0,
}

TARGETS = [
    "calories",
    "intensity",
    "fitness_score",
    "cardiovascular_screening",
    "metabolic_screening",
    "symptom_risk_level",
]

# artifact name -> target and task. This registry is the single source of
# truth for training, evaluation, and inference.
MODEL_SPECS = {
    "calorie_model": {"target": "calories", "task": "regression"},
    "intensity_model": {"target": "intensity", "task": "classification"},
    "fitness_model": {"target": "fitness_score", "task": "regression"},
    "cardiovascular_model": {
        "target": "cardiovascular_screening",
        "task": "classification",
    },
    "metabolic_model": {
        "target": "metabolic_screening",
        "task": "classification",
    },
    "symptom_risk_model": {
        "target": "symptom_risk_level",
        "task": "classification",
    },
    "calorie_nn_model": {"target": "calories", "task": "regression"},
}

MODEL_VERSION = "fitsense-ml-v3"
