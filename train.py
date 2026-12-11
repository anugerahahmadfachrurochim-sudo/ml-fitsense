import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from src.data_schema import validate_dataset
from src.features import build_features
from src.models import ALL_FEATURES, calorie_model, intensity_model


def validate(data):
    validate_dataset(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/activity_health_dataset.csv")
    parser.add_argument("--output", default="models")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.input)
    # JSON is a screening annotation, not a model feature or target.
    if "organ_screening_json" in data:
        data = data.drop(columns=["organ_screening_json"])
    validate(data)
    data = build_features(data)
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["intensity"],
    )
    train, validation = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["intensity"],
    )

    calorie_models = {"gradient_boosting": calorie_model()}
    scores = {}
    best_name = None
    best_mae = float("inf")
    for name, model in calorie_models.items():
        model.fit(train[ALL_FEATURES], train["calories"])
        prediction = model.predict(validation[ALL_FEATURES])
        mae = mean_absolute_error(validation["calories"], prediction)
        scores[name] = {
            "mae": float(mae),
            "rmse": float(mean_squared_error(
                validation["calories"], prediction,
            ) ** 0.5),
            "r2": float(r2_score(validation["calories"], prediction)),
        }
        if mae < best_mae:
            best_name, best_mae = name, mae

    selected_calorie_model = calorie_models[best_name]
    selected_intensity_model = intensity_model()
    selected_intensity_model.fit(train[ALL_FEATURES], train["intensity"])
    calorie_prediction = selected_calorie_model.predict(test[ALL_FEATURES])
    intensity_prediction = selected_intensity_model.predict(test[ALL_FEATURES])
    report = classification_report(
        test["intensity"], intensity_prediction, output_dict=True,
        zero_division=0,
    )
    metrics = {
        "calorie": {
            "selectedModel": best_name,
            "validation": scores,
            "testMae": float(mean_absolute_error(
                test["calories"], calorie_prediction,
            )),
            "testRmse": float(mean_squared_error(
                test["calories"], calorie_prediction,
            ) ** 0.5),
            "testR2": float(r2_score(test["calories"], calorie_prediction)),
        },
        "intensity": {
            "accuracy": float(accuracy_score(
                test["intensity"], intensity_prediction,
            )),
            "macroF1": float(f1_score(
                test["intensity"], intensity_prediction,
                average="macro", zero_division=0,
            )),
            "classificationReport": report,
            "confusionMatrix": confusion_matrix(
                test["intensity"], intensity_prediction,
            ).tolist(),
        },
    }
    joblib.dump(selected_calorie_model, output / "calorie_model.joblib")
    joblib.dump(selected_intensity_model, output / "intensity_model.joblib")
    metadata = {
        "modelVersion": "activity-ml-v2",
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasetRows": int(len(data)),
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "features": ALL_FEATURES,
        "metrics": metrics,
        "limitations": [
            "Bootstrap dataset is synthetic.",
            "Not a medical diagnostic model.",
            "Retrain with consented real-world labeled activity data.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
