"""Generate a broad, de-identified synthetic FitSense training dataset.

The generated values are for software development only. They must never be
used to diagnose, triage, or treat a person.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ACTIVITIES = [
    "fitness", "gym", "home_workout", "jogging", "running", "cycling", "walking",
]
ORGAN_SYSTEMS = [
    "cardiovascular", "respiratory", "metabolic", "neurological",
    "digestive", "musculoskeletal", "renal", "endocrine",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--output", default="data/activity_health_dataset.csv")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    n = args.rows

    activity = rng.choice(ACTIVITIES, n)
    age = rng.integers(16, 80, n)
    sex = rng.choice(["female", "male", "other"], n, p=[0.49, 0.49, 0.02])
    height = rng.normal(168, 10, n).clip(140, 205)
    weight = (height / 100) ** 2 * rng.normal(23.5, 4.0, n).clip(15, 40)
    duration = rng.uniform(8, 180, n)
    speed = np.select(
        [np.isin(activity, ["walking"]), np.isin(activity, ["jogging", "running"]),
         activity == "cycling"],
        [rng.normal(5, 1, n), rng.normal(9.5, 2.5, n), rng.normal(21, 6, n)],
        default=rng.normal(6, 1.5, n),
    ).clip(2, 45)
    distance = speed * duration / 60
    elevation = rng.gamma(2, 15, n)
    resting_hr = (68 + (age - 35) * 0.15 + rng.normal(0, 8, n)).clip(42, 115)
    active_hr = (resting_hr + speed * 4 + rng.normal(0, 8, n)).clip(70, 215)
    pulse = (active_hr + rng.normal(0, 3, n)).clip(50, 220)
    hrv = (65 - age * 0.25 + rng.normal(0, 12, n)).clip(8, 150)
    systolic = (112 + age * 0.25 + weight * 0.15 + rng.normal(0, 10, n)).clip(80, 220)
    diastolic = (72 + age * 0.12 + rng.normal(0, 7, n)).clip(45, 130)
    spo2 = (98 - rng.normal(0, 1.2, n)).clip(88, 100)
    temperature = rng.normal(36.7, 0.35, n).clip(35, 40)
    glucose = (88 + (weight - 70) * 0.25 + age * 0.12 + rng.normal(0, 15, n)).clip(55, 300)
    hba1c = (4.8 + (glucose - 90) * 0.012 + rng.normal(0, 0.35, n)).clip(3.5, 14)
    cholesterol = (170 + weight * 0.4 + age * 0.6 + rng.normal(0, 25, n)).clip(90, 400)
    hemoglobin = rng.normal(14, 1.2, n).clip(7, 19)
    waist = (height * 0.45 + (weight - 65) * 0.45 + rng.normal(0, 5, n)).clip(50, 160)
    body_fat = (weight / (height / 100) ** 2 * 1.2 + rng.normal(0, 4, n)).clip(5, 55)
    sleep = rng.normal(7, 1.4, n).clip(2, 12)
    smoking = rng.choice(["never", "former", "current"], n, p=[.7, .18, .12])
    medication = rng.poisson(1.2, n).clip(0, 10)

    symptom_names = [
        "chest_pain", "shortness_of_breath", "dizziness", "fatigue",
        "palpitations", "cough", "fever", "swelling", "abdominal_pain",
        "headache", "joint_pain", "thirst_excess", "frequent_urination",
    ]
    symptoms = {name: rng.binomial(1, 0.08, n) for name in symptom_names}
    symptom_count = sum(symptoms.values())
    bmi = weight / (height / 100) ** 2
    met = np.select(
        [np.isin(activity, ["walking"]), np.isin(activity, ["jogging", "running"]),
         activity == "cycling", activity == "gym"],
        [3.5, 9.8, 8.0, 7.0], default=6.0,
    )
    calories = (met * 3.5 * weight / 200 * duration + rng.normal(0, 25, n)).clip(10)
    intensity = np.where(speed >= 12, "high", np.where(speed >= 7, "moderate", "low"))
    fitness_score = (50 + speed * 2 + hrv * .12 - resting_hr * .08 - bmi * .4).clip(0, 100)
    cardiovascular = ((systolic >= 140) | (diastolic >= 90) | (active_hr >= 190) |
                      (symptoms["chest_pain"] == 1) | (symptoms["palpitations"] == 1)).astype(int)
    metabolic = ((glucose >= 126) | (hba1c >= 6.5) | (bmi >= 30) |
                 (symptoms["thirst_excess"] == 1) |
                 (symptoms["frequent_urination"] == 1)).astype(int)
    symptom_risk = np.where(symptom_count >= 3, "high", np.where(symptom_count > 0, "moderate", "low"))

    frame = pd.DataFrame({
        "synthetic_user_id": [f"synthetic-{i:06d}" for i in range(n)],
        "activity_kind": activity, "age_years": age, "sex": sex,
        "height_cm": height.round(2), "body_weight_kg": weight.round(2),
        "waist_cm": waist.round(2), "body_fat_percent": body_fat.round(2),
        "duration_minutes": duration.round(2), "distance_km": distance.round(3),
        "speed_kmh": speed.round(3), "elevation_gain_m": elevation.round(2),
        "average_heart_rate": active_hr.round(2), "resting_heart_rate": resting_hr.round(2),
        "heart_rate_variability_ms": hrv.round(2), "pulse_rate_bpm": pulse.round(2),
        "systolic_bp": systolic.round(2), "diastolic_bp": diastolic.round(2),
        "spo2_percent": spo2.round(2), "body_temperature_c": temperature.round(2),
        "fasting_glucose_mg_dl": glucose.round(2), "hba1c_percent": hba1c.round(2),
        "total_cholesterol_mg_dl": cholesterol.round(2), "hemoglobin_g_dl": hemoglobin.round(2),
        "sleep_hours": sleep.round(2), "smoking_status": smoking,
        "medication_count": medication, "symptom_count": symptom_count,
        **symptoms,
        "cadence": np.where(activity == "cycling", rng.normal(85, 10, n),
                            rng.normal(165, 15, n)).clip(50, 220).round(2),
        "calories": calories.round(2), "intensity": intensity,
        "fitness_score": fitness_score.round(2),
        "cardiovascular_screening": cardiovascular,
        "metabolic_screening": metabolic, "symptom_risk_level": symptom_risk,
        "organ_screening_json": [
            json.dumps({system: "insufficient_data" for system in ORGAN_SYSTEMS})
            for _ in range(n)
        ],
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"wrote {len(frame):,} rows to {output}")


if __name__ == "__main__":
    main()
