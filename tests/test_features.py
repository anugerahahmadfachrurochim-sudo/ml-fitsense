import pandas as pd
from src.features import build_features


def test_feature_engineering_adds_pace_and_elevation_features():
    frame = pd.DataFrame([{
        "activity_kind": "running", "body_weight_kg": 70,
        "duration_minutes": 30, "distance_km": 5, "speed_kmh": 10,
        "elevation_gain_m": 20, "average_heart_rate": 150, "cadence": 170,
    }])
    result = build_features(frame)
    assert result.loc[0, "pace_minutes_per_km"] == 6
    assert result.loc[0, "elevation_per_km"] == 4
