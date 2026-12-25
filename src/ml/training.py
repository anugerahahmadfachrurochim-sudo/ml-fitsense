"""Reusable training, model-selection, and evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ..config import MODEL_SPECS
from .models import (
    ALL_FEATURES,
    calorie_model,
    calorie_nn_model,
    fitness_model,
    intensity_model,
    screening_model,
)

FACTORIES = {
    "calorie_model": calorie_model,
    "intensity_model": intensity_model,
    "fitness_model": fitness_model,
    "cardiovascular_model": screening_model,
    "metabolic_model": screening_model,
    "symptom_risk_model": screening_model,
    "calorie_nn_model": calorie_nn_model,
}


def split_dataset(data: pd.DataFrame, seed: int = 42):
    stratify = data["symptom_risk_level"]
    train, test = train_test_split(
        data, test_size=0.2, random_state=seed, stratify=stratify
    )
    train, validation = train_test_split(
        train, test_size=0.2, random_state=seed,
        stratify=train["symptom_risk_level"],
    )
    return train, validation, test


def _regression_metrics(actual, predicted) -> dict:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "mape": float(mean_absolute_percentage_error(actual, predicted)),
    }


def _classification_metrics(actual, predicted, probabilities, classes) -> dict:
    labels = list(classes)
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macroF1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "labels": [str(label) for label in labels],
        "classificationReport": classification_report(
            actual, predicted, output_dict=True, zero_division=0, labels=labels,
        ),
        "confusionMatrix": confusion_matrix(
            actual, predicted, labels=labels,
        ).tolist(),
    }
    try:
        if len(labels) == 2:
            metrics["rocAuc"] = float(
                roc_auc_score(actual, np.asarray(probabilities)[:, 1])
            )
        else:
            metrics["rocAucOvrMacro"] = float(
                roc_auc_score(
                    actual,
                    np.asarray(probabilities),
                    multi_class="ovr",
                    average="macro",
                    labels=labels,
                )
            )
        metrics["rocAucStatus"] = "computed"
    except ValueError:
        metrics["rocAucStatus"] = "not_applicable"
    return metrics


def train_and_evaluate(name: str, train: pd.DataFrame, validation: pd.DataFrame):
    spec = MODEL_SPECS[name]
    target, task = spec["target"], spec["task"]
    model = FACTORIES[name]()
    model.fit(train[ALL_FEATURES], train[target])
    predicted = model.predict(validation[ALL_FEATURES])

    if task == "regression":
        metrics = _regression_metrics(validation[target], predicted)
    else:
        probabilities = model.predict_proba(validation[ALL_FEATURES])
        metrics = _classification_metrics(
            validation[target], predicted, probabilities, model.classes_
        )
    metrics["task"] = task
    metrics["target"] = target
    return model, metrics


def evaluate_on_test(model, test: pd.DataFrame, task: str, target: str) -> dict:
    predicted = model.predict(test[ALL_FEATURES])
    if task == "regression":
        return _regression_metrics(test[target], predicted)
    probabilities = model.predict_proba(test[ALL_FEATURES])
    return _classification_metrics(
        test[target], predicted, probabilities, model.classes_
    )
