import pandas as pd

from src.data.features import build_features, supplied_columns


def test_feature_engineering_adds_pace_and_elevation_features():
    frame = pd.DataFrame(
        [
            {
                "activity_kind": "running",
                "body_weight_kg": 70,
                "duration_minutes": 30,
                "distance_km": 5,
                "speed_kmh": 10,
                "elevation_gain_m": 20,
                "average_heart_rate": 150,
                "cadence": 170,
                "height_cm": 170,
                "age_years": 30,
            }
        ]
    )
    result = build_features(frame)
    assert result.loc[0, "pace_minutes_per_km"] == 6
    assert result.loc[0, "elevation_per_km"] == 4
    assert 24 < result.loc[0, "bmi"] < 25
    assert result.loc[0, "max_heart_rate_expected"] == 208 - 0.7 * 30


def test_missing_inputs_are_filled_but_marked_as_not_supplied():
    frame = pd.DataFrame([{"activity_kind": "walking"}])
    result = build_features(frame)
    assert result.loc[0, "height_cm"] > 0
    assert "height_cm" not in supplied_columns(frame)
