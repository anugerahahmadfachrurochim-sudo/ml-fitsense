from dataclasses import dataclass

import pandas as pd

from ..config import FEATURES
from ..domain.health_screening import SUPPORTED_RANGES

# Bounds are physiological plausibility limits, not clinical thresholds;
# values outside them indicate unit or sensor errors.
RANGES = SUPPORTED_RANGES

TRAINING_TARGETS = ("calories", "intensity", "fitness_score")


@dataclass(frozen=True)
class DatasetReport:
    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int


def validate_dataset(
    frame: pd.DataFrame, require_targets: bool = True
) -> DatasetReport:
    required = FEATURES + list(TRAINING_TARGETS) if require_targets else FEATURES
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
