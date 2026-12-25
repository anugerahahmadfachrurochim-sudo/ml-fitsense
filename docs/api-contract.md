# FitSense ML Inference Contract

`ActivityPredictor.predict(activity, locale)` returns one JSON object.
`locale` is `id` (default) or `en`. Stable ids never change with language.

## Request

```json
{
  "activity_kind": "running",
  "body_weight_kg": 70,
  "height_cm": 172,
  "age_years": 32,
  "sex": "male",
  "waist_cm": 86,
  "fitness_level": "moderate",
  "hand_dominance": "right",
  "exercise_target": "improve_endurance",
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
  "source": "manual",
  "observed_at": "2026-12-12T08:00:00+00:00"
}
```

Every field is optional. Missing fields are filled from documented defaults
and are listed in `evidence.missingFields`; a default is never reported as a
measurement.

## Response shape

```json
{
  "locale": "id",
  "modelVersion": "fitsense-ml-v3",
  "predictions": {
    "calories": {"status": "ok", "value": 417.48, "unit": "kcal"},
    "intensity": {
      "status": "ok",
      "label": "moderate",
      "labelText": "Sedang",
      "confidence": 0.8761,
      "probabilities": {"low": 0.0197, "moderate": 0.8761, "high": 0.1041}
    },
    "fitness": {"status": "ok", "value": 58.64},
    "cardiovascularScreening": {
      "status": "ok",
      "label": "0",
      "confidence": 0.9781,
      "interpretation": "Indikator berada dalam rentang referensi umum."
    },
    "metabolicScreening": {"status": "ok", "label": "0"},
    "symptomRisk": {
      "status": "ok",
      "label": "moderate",
      "labelText": "Sedang"
    }
  },
  "healthScreening": {
    "bmi": 23.66,
    "bmiCategory": "ideal",
    "bmiCategoryLabel": "Berat badan ideal",
    "idealWeightKg": {"min": 54.7, "max": 73.7},
    "symptomRisk": "moderate",
    "vitalFlags": {"bloodPressure": false, "heartRate": false},
    "organSystems": {
      "cardiovascular": {
        "status": "reference",
        "statusLabel": "Tidak ada sinyal dari data yang dilaporkan",
        "evidence": [],
        "note": "Sistem organ disimpulkan dari data yang Anda laporkan, bukan pemeriksaan langsung."
      }
    },
    "screeningOnly": true
  },
  "recommendations": [
    {"key": "rec_intensity_moderate", "text": "Intensitas sedang. Pertahankan ritme dan tambah durasi secara bertahap."}
  ],
  "disclaimer": "Hasil ini hanya skrining edukasional, bukan diagnosis.",
  "disclaimers": {
    "id": ["..."],
    "en": ["..."]
  },
  "evidence": {
    "suppliedFields": ["..."],
    "missingFields": ["..."],
    "note": "..."
  }
}
```

## Semantics

- `label` is a stable machine value; `labelText` is localized display text.
- `interpretation` is localized text for binary screening outputs.
- `confidence` is the maximum class probability of that model, not medical
  certainty.
- `evidence.suppliedFields` is the only list of values the caller actually
  measured. Everything else was defaulted.
- `organSystems.*.status` is `signal`, `reference`, or `insufficient`.
- The response always states that it is screening, not diagnosis.

## Never claim

The model must never say that it measured an organ, diagnosed a disease, or
replaced a clinician. Values such as glucose, blood pressure, heart rate, and
hemoglobin must come from a device, lab, wearable, or user entry.

## HTTP routes

| Route | Purpose |
| --- | --- |
| `GET /health` | Liveness probe. |
| `GET /models` | Registry metadata and whether the artifacts pass the compatibility gate. |
| `POST /analyze` | Rules envelope plus the trained-model section. |
| `POST /predict` | Trained-model report only; `503` when the registry is rejected. |
| `POST /motion/predict` | Backend fallback for a validated accelerometer/gyroscope window. |

When `FITSENSE_ML_API_KEY` is set, `/analyze` and `/predict` require the
`x-api-key` header; `/health` and `/models` stay public.

### `POST /motion/predict`

The motion fallback accepts a fixed window of smartphone sensor samples:

```json
{
  "window_id": "window-1",
  "samples": [
    {
      "accelerometer_x": 0.8,
      "accelerometer_y": 0.1,
      "accelerometer_z": 9.8,
      "gyroscope_x": 0.1,
      "gyroscope_y": 0.1,
      "gyroscope_z": 0.1
    }
  ]
}
```

The response is explicitly marked as a backend fallback:

```json
{
  "windowId": "window-1",
  "activity": "walking",
  "confidence": 0.9,
  "isUnknown": false,
  "source": "backend_fallback",
  "modelVersion": "motion-baseline-v1",
  "featureVersion": "motion-features-v1"
}
```

### `models` section of `/analyze`

Added when the registry is compatible. The health part of `result` stays
rules-only; a model can never override it.

```json
{
  "models": {
    "modelVersion": "fitsense-ml-v3",
    "predictions": {
      "calories": {"status": "ok", "value": 417.48, "unit": "kcal"},
      "intensity": {"status": "ok", "label": "moderate", "confidence": 0.87}
    },
    "recommendations": [{"key": "rec_intensity_moderate", "text": "..."}],
    "disclaimer": "Hasil ini hanya skrining edukasional, bukan diagnosis.",
    "locale": "id"
  }
}
```

### `POST /predict`

Returns the full `ActivityPredictor.predict` report (the same fields shown in
the response shape above) wrapped with its baseline metadata:

```json
{
  "locale": "id",
  "status": "ok",
  "confidence": 0.7,
  "dataQuality": "high",
  "modelVersion": "fitsense-ml-v3",
  "ruleVersion": "fitness-rules-v1",
  "baseline": {"activityKind": "gym", "intensity": "moderate"},
  "predictions": {"...": "..."},
  "healthScreening": {"...": "..."},
  "recommendations": [{"key": "rec_gym_recovery", "text": "..."}],
  "disclaimers": {"id": ["..."], "en": ["..."]}
}
```

### `GET /models`

```json
{
  "status": "ready",
  "reasons": [],
  "modelVersion": "fitsense-ml-v3",
  "trainedAt": "2026-12-11T19:33:07.544949+00:00",
  "modules": ["calorie_model", "..."],
  "locales": ["id", "en"],
  "limitations": ["The bootstrap dataset is synthetic, not real user data."]
}
```

`status` is `rejected` with stable `reasons` when the artifacts fail the gate
(for example `incompatible_feature_version`).
