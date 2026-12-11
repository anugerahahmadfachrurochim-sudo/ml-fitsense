"""Bilingual inference contract shared by backend and mobile integrations."""

SUPPORTED_LOCALES = ("id", "en")
SUPPORTED_ACTIVITIES = (
    "fitness", "gym", "home_workout", "jogging", "running", "cycling", "walking",
)
SUPPORTED_PROFILES = ("general", "athlete", "older_adult", "chronic_condition")
BIOMETRIC_FIELDS = (
    "average_heart_rate", "resting_heart_rate", "heart_rate_variability_ms",
    "pulse_rate_bpm", "systolic_bp", "diastolic_bp", "spo2_percent",
    "body_temperature_c", "fasting_glucose_mg_dl", "hba1c_percent",
    "total_cholesterol_mg_dl", "hemoglobin_g_dl",
)
BODY_METRIC_FIELDS = (
    "height_cm", "body_weight_kg", "waist_cm", "body_fat_percent",
)
LAB_FIELDS = (
    "fasting_glucose_mg_dl", "hba1c_percent", "total_cholesterol_mg_dl",
    "hemoglobin_g_dl",
)
DATA_SOURCES = (
    "manual", "sensor", "wearable", "gps", "strava", "glucometer", "ecg", "lab",
    "integration",
)
RESULT_STATUSES = ("ok", "insufficient_data", "stale", "invalid", "error")
DATA_QUALITIES = ("high", "medium", "low", "insufficient")
