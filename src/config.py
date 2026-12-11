from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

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
TARGETS = [
    "calories", "intensity", "fitness_score", "cardiovascular_screening",
    "metabolic_screening", "symptom_risk_level", "organ_screening_json",
]
