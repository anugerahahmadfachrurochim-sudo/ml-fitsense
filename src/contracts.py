"""Bilingual inference contract shared by backend and mobile integrations."""

SUPPORTED_LOCALES = ("id", "en")
SUPPORTED_ACTIVITIES = (
    "fitness", "gym", "home_workout", "jogging", "running", "cycling", "walking",
)
BIOMETRIC_FIELDS = (
    "average_heart_rate", "resting_heart_rate", "heart_rate_variability_ms",
    "pulse_rate_bpm", "systolic_bp", "diastolic_bp", "spo2_percent",
    "body_temperature_c", "fasting_glucose_mg_dl", "hba1c_percent",
)
