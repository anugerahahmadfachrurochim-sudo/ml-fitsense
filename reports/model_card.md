# FitSense ML Model Card

- Version: `fitsense-ml-v3`
- Trained: 2026-12-11T19:33:07.544949+00:00
- Dataset rows: 20000
- Locales: id, en

## Modules

| Module | Task | Target | Test metric |
|---|---|---|---|
| `calorie_model` | regression | `calories` | R2 0.9928 |
| `intensity_model` | classification | `intensity` | macroF1 1.0000 |
| `fitness_model` | regression | `fitness_score` | R2 0.9994 |
| `cardiovascular_model` | classification | `cardiovascular_screening` | macroF1 0.9997 |
| `metabolic_model` | classification | `metabolic_screening` | macroF1 0.9989 |
| `symptom_risk_model` | classification | `symptom_risk_level` | macroF1 1.0000 |

## Limitations

- The bootstrap dataset is synthetic, not real user data.
- This is educational screening, not medical diagnosis.
- Organ systems are inferred from reported data, not directly examined.
- Retrain with consented real-world activity and health data.

This model card is informational. The system is not a medical device.
