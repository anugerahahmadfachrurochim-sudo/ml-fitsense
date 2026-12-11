# ML Inference Flow

Alur inferensi bilingual. / Bilingual inference flow.

```mermaid
sequenceDiagram
    participant Client as Mobile / Backend
    participant Pred as ActivityPredictor
    participant Feat as Feature pipeline
    participant Reg as Model registry
    participant Health as Health screening
    participant L10n as Localization id/en

    Client->>Pred: activity payload + locale
    Pred->>Feat: normalize defaults + derived features
    Feat->>Reg: unified feature vector
    Reg-->>Pred: calories, intensity, fitness
    Reg-->>Pred: cardiovascular, metabolic, symptom risk
    Pred->>Health: vitals + symptoms + supplied fields
    Health-->>Pred: BMI, ideal weight, flags, organ signals
    Pred->>L10n: recommendation and disclaimer keys
    L10n-->>Pred: Indonesian or English text
    Pred-->>Client: JSON report with both disclaimer languages
```

## Modules

| Module | Task | Output |
|---|---|---|
| `calorie_model` | regression | calories in kcal |
| `intensity_model` | classification | low / moderate / high |
| `fitness_model` | regression | fitness score |
| `cardiovascular_model` | classification | screening signal |
| `metabolic_model` | classification | screening signal |
| `symptom_risk_model` | classification | low / moderate / high |

## Evidence rule

`evidence.suppliedFields` lists what the caller actually measured. Missing
fields are filled from documented defaults and listed in
`evidence.missingFields`; they are never presented as measurements.

## Safety rule

Every response states that it is educational screening, not a diagnosis, in
both languages. Organ-system output is an association from reported data,
not an examination.
