# FitSense Activity & Health ML

Reproducible ML workspace for FitSense, located at the project root:

```text
C:\Users\Nnoeccell\Applikasi-Penelitian\ml
```

It covers seven sports (fitness, gym, home workout, jogging, running, cycling,
walking), body metrics, heart rate and pulse, blood pressure, oxygen
saturation, temperature, glucose, HbA1c, cholesterol, hemoglobin, sleep,
reported symptoms, and broad organ-system screening.

**Safety:** this is educational screening, not a diagnosis or a medical
device. Organ-system output means “screening signal from reported data”, never
direct organ inspection. The bootstrap dataset is synthetic; metrics are only
meaningful after retraining on consented, labeled real-world data.

## Architecture

```text
observation payload (manual / sensor / wearable / GPS / lab)
        │
        ▼
observation_schema.parse_observation  ── rejects invalid values
        │
        ▼
data_quality.assess_observation_quality
        │
        ├──► fitness_rules.classify_activity
        ├──► health_screening.screen_health
        │        ├─ BMI + ideal weight range
        │        ├─ vital flags (BP, HR, glucose, SpO2, temperature)
        │        ├─ organ-system screening signals
        │        └─ bilingual warnings
        │
        ▼
services.service.analyze  ── deterministic envelope (locale: id | en)
        │
        ▼
ml.inference.ActivityPredictor ── trained model registry
        ├─ calorie_model
        ├─ intensity_model
        ├─ fitness_model
        ├─ cardiovascular_model
        ├─ metabolic_model
        └─ symptom_risk_model
```

## Structure

```text
ml/
├── data/                       generated datasets
├── docs/                       pipeline, dictionary, and API contract
├── models/                     serialized models + metadata
├── reports/                    evaluation report + model card
├── src/
│   ├── api/                    FastAPI app and routes (/health, /analyze, /predict)
│   ├── data/                   dataset validation, quality checks, features
│   ├── domain/                 observation schema, screening, fitness rules
│   ├── ml/                     models, training, evaluation, registry, inference, monitoring, clustering
│   ├── services/               intelligence service and prediction facade
│   ├── config.py               features, sports, activity kinds, paths
│   ├── contracts.py            bilingual client contract constants
│   └── localization.py         ID/EN message catalog
├── tests/                      data, feature, model, service, and API tests
├── Dockerfile                  container image for the ML API
├── generate_dataset.py         synthetic bootstrap generator
├── build_dataset_from_export.py  real app exports -> training CSV
├── train.py                    multi-module training + reports
├── run_inference.py            bilingual inference smoke test
├── install_and_train.ps1       Windows setup and full run
└── requirements.txt
```

## Commands

Use **Python 3.11-3.15**: the pinned scientific stack ships wheels for those
versions. Outside that range scikit-learn is built from source and fails.

Run everything from the project virtual environment. The trained model
artifacts are tied to the scikit-learn version in `requirements.txt`; a
different global installation cannot load them.

```powershell
cd C:\Users\Nnoeccell\Applikasi-Penelitian\ml
python -m pip install -r requirements.txt
python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
python train.py --input data/activity_health_dataset.csv --output models
python cluster.py --input data/activity_health_dataset.csv --output models
python -m pytest
python run_inference.py --locale id
python run_inference.py --locale en
```

## Models

| Artifact | Task | Target |
|---|---|---|
| `calorie_model.joblib` | regression | calories |
| `intensity_model.joblib` | classification | intensity |
| `fitness_model.joblib` | regression | fitness score |
| `cardiovascular_model.joblib` | classification | cardiovascular screening |
| `metabolic_model.joblib` | classification | metabolic screening |
| `symptom_risk_model.joblib` | classification | symptom risk level |

`models/metadata.json` records features, splits, metrics, locales, and
limitations. `reports/model_card.md` is the human-readable model card.

## Segmentation

`cluster.py` groups every row with K-Means over all engineered features:
activity metrics, body measurements, cardiovascular and metabolic signals,
symptoms, and lifestyle inputs. The number of clusters is chosen by
silhouette score unless `--clusters` is given. It writes
`models/segments.joblib` and `reports/segmentation_report.{json,md}`. Targets
are reported per segment as context, never used to form the groups, and a
segment is descriptive only, not a diagnosis.

## Bilingual contract

Every response carries a `locale` (`id` or `en`) plus stable machine ids.
Human-readable text is resolved from `src/localization.py`; a response also
includes both language variants of the safety disclaimers so a client can
switch language without calling again. Indonesian is the default.

## Limitations

- The bootstrap dataset is synthetic and labels are rule-derived.
- Medical models are not validated for clinical use.
- The system cannot measure organs, blood values, or heart rate by itself; it
  only uses values that a device, lab, wearable, or user actually supplies.
- Retrain with consented, de-identified, professionally labeled data before
  making any health claim.
