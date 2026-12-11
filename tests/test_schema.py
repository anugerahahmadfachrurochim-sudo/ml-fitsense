import pandas as pd
from src.data_schema import validate_dataset


def test_dataset_schema_accepts_activity_row():
    frame = pd.DataFrame([{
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
    }])
    report = validate_dataset(frame)
    assert report.rows == 1
