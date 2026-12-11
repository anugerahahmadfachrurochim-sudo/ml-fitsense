import pandas as pd


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["pace_minutes_per_km"] = (
        result["duration_minutes"] / result["distance_km"].clip(lower=0.01)
    )
    result["heart_rate_reserve_proxy"] = (
        result["average_heart_rate"] / 200
    ).clip(0, 1)
    result["elevation_per_km"] = (
        result["elevation_gain_m"] / result["distance_km"].clip(lower=0.01)
    )
    return result
