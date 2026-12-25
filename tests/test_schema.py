import pandas as pd

from src.config import FEATURE_DEFAULTS
from src.data.data_schema import validate_dataset


def _full_row(**overrides):
    row = dict(FEATURE_DEFAULTS)
    row.update(
        {
            "activity_kind": "running",
            "body_weight_kg": 70,
            "duration_minutes": 30,
            "distance_km": 5,
            "speed_kmh": 10,
            "elevation_gain_m": 20,
            "average_heart_rate": 150,
            "cadence": 170,
            "calories": 350,
            "intensity": "moderate",
            "fitness_score": 62,
        }
    )
    row.update(overrides)
    return row


def test_dataset_schema_accepts_complete_activity_row():
    report = validate_dataset(pd.DataFrame([_full_row()]))
    assert report.rows == 1


def test_dataset_schema_rejects_impossible_blood_pressure():
    frame = pd.DataFrame(
        [_full_row(systolic_bp=80, diastolic_bp=120)]
    )
    try:
        validate_dataset(frame)
    except ValueError as error:
        assert "systolic_bp" in str(error)
    else:
        raise AssertionError("expected invalid blood pressure to be rejected")
