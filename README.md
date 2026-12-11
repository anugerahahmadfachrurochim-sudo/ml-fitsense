# FitSense Activity & Health ML

This directory contains the complete reproducible FitSense activity ML
pipeline. It is not a medical diagnostic system.

The dataset generator covers fitness, gym, home workout, jogging, running,
cycling, walking, body measurements, heart rate, pulse, HRV, blood pressure,
oxygen saturation, temperature, glucose, HbA1c, cholesterol, hemoglobin,
sleep, symptoms, and broad organ-system screening labels. Organ-system output
means “screening signal/insufficient data”, not a claim that the app can
inspect or diagnose an organ.

## Structure

- `data/`: raw, validated, and processed datasets.
- `models/`: versioned serialized models and metadata.
- `src/`: schema validation, feature engineering, model factories, inference,
  health screening, localization, contracts, and monitoring.
- `tests/`: automated data and feature tests.
- `reports/`: evaluation reports and drift reports.
- `generate_dataset.py`: synthetic bootstrap data generator.
- `train.py`: training, model selection, evaluation, and artifact writer.
- `run_inference.py`: local inference smoke test.
- `install_and_train.ps1`: Windows setup and full training command.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
python train.py --input data/activity_dataset.csv --output models
python -m pytest
python run_inference.py --activity '{"activity_kind":"running","body_weight_kg":70,"duration_minutes":30,"distance_km":5,"speed_kmh":10,"elevation_gain_m":20,"average_heart_rate":150,"cadence":170}'
```

Models:

- `calorie_model.joblib`: calorie regression model
- `intensity_model.joblib`: intensity classifier
- `metadata.json`: feature order, metrics, and model version

Use real, consented, de-identified activity records for production retraining.
# FitSense ML

FitSense ML provides explainable fitness intelligence and bounded health
screening signals for the mobile and backend applications.

## Supported domains

Fitness, gym, home workout, jogging, running, cycling, walking, body metrics,
heart rate/pulse, blood pressure, glucose, oxygen saturation, temperature,
symptoms, and supplied ECG/lab summaries.

## Safety boundary

Outputs are forecasts, fitness guidance, trends, or screening signals. They
are not diagnoses and do not directly inspect organs. The health layer only
uses observations supplied by the user, sensors, wearables, glucometers, ECG,
labs, or approved integrations. Missing, stale, malformed, or conflicting data
causes abstention or a deterministic fallback; values are never invented.

## Runtime modes

- Deterministic rules always run locally and on the backend.
- Lightweight local inference may be added only with a versioned compatible
  artifact.
- Heavier model inference runs through the backend/cloud adapter when online.
- Every result carries status, confidence, data quality, source, timestamps,
  model/rule version, explanations, limitations, and safety keys.

## Development

```powershell
pip install -r requirements-dev.txt
python -m pytest
```
