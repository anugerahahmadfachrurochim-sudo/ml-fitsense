# FitSense ML Pipeline Flow

## End-to-end pipeline

```mermaid
flowchart TD
    A[Raw observations: manual, sensor, wearable, GPS, Strava, glucometer, ECG summary, lab summary] --> B[Schema validation]
    B -->|Malformed, unit error, out of range| C[Reject with a stable reason key]
    B --> D[Data quality: source, timestamp, staleness, finiteness]
    D --> E[Feature pipeline: pace, heart-rate reserve proxy, elevation per km]
    E --> F[Deterministic health and fitness rules]
    F --> G{Model artifact compatible?}
    G -->|No or unavailable| H[Rules-only result]
    G -->|Yes| I[ML inference: calories, intensity]
    I --> J[Calibration and confidence checks]
    J -->|Low confidence or quality| H
    H --> K[Shared result envelope]
    J --> K
    K --> L[Status, confidence, data quality, sources, timestamps, model/rule version, explanations, limitations, safety flags]
    L --> M[Backend adapter and mobile localization ID/EN]
```

## Covered domains

- Activities: fitness, gym, home workout, jogging, running, cycling, walking.
- Body metrics: height, weight, BMI, healthy-weight range, waist, body fat.
- Vitals: heart rate, resting heart rate, pulse, blood pressure, oxygen
  saturation, body temperature.
- Labs: fasting glucose, HbA1c, total cholesterol, hemoglobin.
- Symptoms: catalog mapped to 12 body-system groups with red flags.
- Profiles: general, athlete, older adult, chronic condition.

## Safety invariants

1. Medical/organ-system output stays deterministic and rules-only until
   validated datasets and independent evaluation exist.
2. Out-of-range or malformed values are rejected, never clamped or invented.
3. Missing, stale, conflicting, or low-quality data causes abstention or a
   downgraded result.
4. Organ-system output is a screening association from supplied data, never a
   claim of direct organ inspection or diagnosis.
5. Every result carries version, provenance, limitations, and safety flags.

## Evaluation

- Unit and contract tests: `python -m pytest`.
- Dataset validation: `validate_dataset` rejects missing columns, nulls,
  non-positive durations, implausible physiology, and inverted blood pressure.
- Model releases require calibration reporting, per-profile metrics, and
  aggregate-only evaluation cells large enough for a stable estimate.
- `model_registry` refuses to serve an artifact whose checksum, feature
  version, supported profiles, release status, or medical validation gates do
  not match. Medical use additionally requires a validated, calibrated model.
- `evaluation.release_gate` blocks a release when any required profile is
  missing, its cell is too small, or its calibration error exceeds the limit.
