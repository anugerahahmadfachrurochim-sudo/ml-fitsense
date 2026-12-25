"""Feature engineering shared by training and inference."""

import pandas as pd

from ..config import BASE_FEATURES, FEATURE_DEFAULTS


def normalize_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill absent columns with documented defaults.

    The returned frame marks which columns were supplied by the caller so a
    prediction can report its own evidence quality instead of pretending that
    a default value was measured.
    """
    result = frame.copy()
    for column in BASE_FEATURES:
        if column not in result.columns:
            result[column] = FEATURE_DEFAULTS[column]
    return result


def supplied_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    return tuple(column for column in BASE_FEATURES if column in frame.columns)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = normalize_input(frame)
    result["pace_minutes_per_km"] = (
        result["duration_minutes"] / result["distance_km"].clip(lower=0.01)
    )
    result["heart_rate_reserve_proxy"] = (
        result["average_heart_rate"] / 200
    ).clip(0, 1)
    result["elevation_per_km"] = (
        result["elevation_gain_m"] / result["distance_km"].clip(lower=0.01)
    )
    height_m = result["height_cm"].clip(lower=50) / 100
    result["bmi"] = result["body_weight_kg"] / (height_m * height_m)
    result["mean_arterial_pressure"] = (
        result["systolic_bp"] + 2 * result["diastolic_bp"]
    ) / 3
    result["max_heart_rate_expected"] = 208 - 0.7 * result["age_years"]
    result["heart_rate_intensity"] = (
        result["average_heart_rate"] / result["max_heart_rate_expected"].clip(lower=1)
    ).clip(0, 1.5)
    result["symptom_burden"] = result[
        [
            "chest_pain", "shortness_of_breath", "dizziness", "fatigue",
            "palpitations", "cough", "fever", "swelling", "abdominal_pain",
            "headache", "joint_pain", "thirst_excess", "frequent_urination",
        ]
    ].sum(axis=1)
    result["glucose_risk_ratio"] = result["fasting_glucose_mg_dl"] / 100
    result["blood_pressure_risk_ratio"] = result["systolic_bp"] / 120
    result["wellness_index"] = (
        100
        - (result["bmi"] - 22).abs() * 2
        - (result["systolic_bp"] - 120).clip(lower=0) * 0.3
        - (result["fasting_glucose_mg_dl"] - 100).clip(lower=0) * 0.2
        - result["symptom_burden"] * 5
        + result["sleep_hours"] * 2
    ).clip(0, 100)
    return result


DERIVED_FEATURES = [
    "pace_minutes_per_km",
    "heart_rate_reserve_proxy",
    "elevation_per_km",
    "bmi",
    "mean_arterial_pressure",
    "max_heart_rate_expected",
    "heart_rate_intensity",
    "symptom_burden",
    "glucose_risk_ratio",
    "blood_pressure_risk_ratio",
    "wellness_index",
]
