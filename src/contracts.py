"""Bilingual inference contract shared by backend and mobile integrations.

Single source of truth for the vocabulary the API may return. Severity and
quality ranks decide which value wins when several modules disagree.
"""

from .config import ACTIVITY_KINDS, SUPPORTED_LOCALES as _SUPPORTED_LOCALES

SUPPORTED_LOCALES = _SUPPORTED_LOCALES
SUPPORTED_ACTIVITIES = ACTIVITY_KINDS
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

# Higher rank means a more severe status or a worse data quality.
STATUS_SEVERITY = {
    "ok": 0,
    "stale": 1,
    "insufficient_data": 2,
    "invalid": 3,
    "error": 4,
}
QUALITY_RANK = {
    "high": 0,
    "medium": 1,
    "low": 2,
    "insufficient": 3,
}
RESULT_STATUSES = tuple(STATUS_SEVERITY)
DATA_QUALITIES = tuple(QUALITY_RANK)
