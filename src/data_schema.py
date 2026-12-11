from dataclasses import dataclass
import pandas as pd
from .config import FEATURES, TARGETS

# Column -> (minimum, maximum). Bounds are physiological plausibility limits,
# not clinical thresholds; values outside them indicate unit or sensor errors.
RANGES = {
    "height_cm": (80, 250),
    "body_weight_kg": (20, 400),
    "systolic_bp": (40, 300),
    "diastolic_bp": (20, 200),
    "resting_heart_rate": (20, 200),
    "average_heart_rate": (20, 250),
    "pulse_rate_bpm": (20, 250),
    "spo2_percent": (50, 100),
    "body_temperature_c": (30, 45),
    "fasting_glucose_mg_dl": (20, 700),
    "hba1c_percent": (3, 20),
    "total_cholesterol_mg_dl": (50, 800),
    "hemoglobin_g_dl": (2, 25),
    "sleep_hours": (0, 24),
    "age_years": (0, 120),
}


@dataclass(frozen=True)
class DatasetReport:
    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int


def validate_dataset(frame: pd.DataFrame, require_targets: bool = True) -> DatasetReport:
    required = (
        FEATURES + TARGETS[:3]
        if require_targets and len(frame) > 1
        else ["activity_kind", "body_weight_kg", "duration_minutes",
              "distance_km", "speed_kmh", "elevation_gain_m",
              "average_heart_rate", "cadence", "calories", "intensity"]
        if require_targets
        else FEATURES
    )
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame[required].isnull().any().any():
        raise ValueError("Dataset contains null values")
    if (frame["duration_minutes"] <= 0).any():
        raise ValueError("duration_minutes must be positive")
    if (frame["body_weight_kg"] < 20).any():
        raise ValueError("body_weight_kg is below supported range")
    for column, (low, high) in RANGES.items():
        if column not in frame:
            continue
        if (frame[column] < low).any() or (frame[column] > high).any():
            raise ValueError(f"{column} is outside supported range")
    if {"systolic_bp", "diastolic_bp"}.issubset(frame.columns) and (
        frame["systolic_bp"] <= frame["diastolic_bp"]
    ).any():
        raise ValueError("systolic_bp must exceed diastolic_bp")
    return DatasetReport(
        rows=len(frame),
        columns=len(frame.columns),
        missing_values=int(frame.isnull().sum().sum()),
        duplicate_rows=int(frame.duplicated().sum()),
    )
