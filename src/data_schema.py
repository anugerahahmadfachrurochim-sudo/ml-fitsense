from dataclasses import dataclass
import pandas as pd
from .config import FEATURES, TARGETS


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
    if "height_cm" in frame and (
        (frame["height_cm"] < 80).any() or (frame["height_cm"] > 250).any()
    ):
        raise ValueError("height_cm is outside supported range")
    if "spo2_percent" in frame and (
        (frame["spo2_percent"] < 50).any() or (frame["spo2_percent"] > 100).any()
    ):
        raise ValueError("spo2_percent is outside supported range")
    if "fasting_glucose_mg_dl" in frame and (frame["fasting_glucose_mg_dl"] <= 0).any():
        raise ValueError("fasting_glucose_mg_dl must be positive")
    return DatasetReport(
        rows=len(frame),
        columns=len(frame.columns),
        missing_values=int(frame.isnull().sum().sum()),
        duplicate_rows=int(frame.duplicated().sum()),
    )
