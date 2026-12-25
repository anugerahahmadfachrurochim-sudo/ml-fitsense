import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.ml.inference import ActivityPredictor

DEMO_ACTIVITY = {
    "activity_kind": "running",
    "body_weight_kg": 70,
    "height_cm": 172,
    "age_years": 32,
    "sex": "male",
    "duration_minutes": 35,
    "distance_km": 5.6,
    "speed_kmh": 9.6,
    "elevation_gain_m": 24,
    "average_heart_rate": 152,
    "resting_heart_rate": 68,
    "pulse_rate_bpm": 88,
    "heart_rate_variability_ms": 38,
    "systolic_bp": 128,
    "diastolic_bp": 82,
    "spo2_percent": 97,
    "body_temperature_c": 36.8,
    "fasting_glucose_mg_dl": 104,
    "hba1c_percent": 5.6,
    "total_cholesterol_mg_dl": 196,
    "hemoglobin_g_dl": 14.6,
    "waist_cm": 86,
    "body_fat_percent": 21,
    "sleep_hours": 6.4,
    "smoking_status": "never",
    "cadence": 168,
    "chest_pain": 0,
    "shortness_of_breath": 0,
    "dizziness": 0,
    "fatigue": 1,
    "palpitations": 0,
    "thirst_excess": 0,
    "frequent_urination": 0,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="models")
    parser.add_argument("--activity", default=None)
    parser.add_argument("--locale", default="id", choices=["id", "en"])
    args = parser.parse_args()
    activity = json.loads(args.activity) if args.activity else dict(DEMO_ACTIVITY)
    activity.setdefault("source", "manual")
    activity.setdefault("observed_at", datetime.now(timezone.utc).isoformat())
    result = ActivityPredictor(Path(args.models)).predict(
        activity, locale=args.locale
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
