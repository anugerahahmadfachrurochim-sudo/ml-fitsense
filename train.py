"""Train, evaluate, and persist every FitSense activity and health model."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.config import (
    MODEL_SPECS,
    MODEL_VERSION,
    SPORTS,
    SUPPORTED_LOCALES,
)
from src.data.data_schema import validate_dataset
from src.data.features import build_features
from src.localization import message
from src.ml.models import ALL_FEATURES
from src.ml.training import evaluate_on_test, split_dataset, train_and_evaluate

LIMITATIONS = {
    "id": [
        "Dataset bootstrap masih sintetis, bukan data pengguna nyata.",
        "Model ini skrining edukasional, bukan diagnosis medis.",
        "Sistem organ disimpulkan dari data yang dilaporkan, bukan pemeriksaan langsung.",
        "Latih ulang dengan data aktivitas dan kesehatan nyata yang berizin.",
    ],
    "en": [
        "The bootstrap dataset is synthetic, not real user data.",
        "This is educational screening, not medical diagnosis.",
        "Organ systems are inferred from reported data, not directly examined.",
        "Retrain with consented real-world activity and health data.",
    ],
}


def _dataset_summary(data: pd.DataFrame) -> dict:
    return {
        "rows": int(len(data)),
        "sports": sorted(data["activity_kind"].unique().tolist()),
        "synthetic": True,
        "sportsCovered": list(SPORTS),
        "targets": {name: spec["target"] for name, spec in MODEL_SPECS.items()},
        "columns": int(len(data.columns)),
    }


def _model_card(metadata: dict) -> str:
    lines = [
        "# FitSense ML Model Card",
        "",
        f"- Version: `{metadata['modelVersion']}`",
        f"- Trained: {metadata['trainedAt']}",
        f"- Dataset rows: {metadata['dataset']['rows']}",
        f"- Locales: {', '.join(SUPPORTED_LOCALES)}",
        "",
        "## Modules",
        "",
        "| Module | Task | Target | Test metric |",
        "|---|---|---|---|",
    ]
    for name, module in metadata["modules"].items():
        test = module["test"]
        metric = (
            f"R2 {test.get('r2', 0):.4f}"
            if module["task"] == "regression"
            else f"macroF1 {test.get('macroF1', 0):.4f}"
        )
        lines.append(
            f"| `{name}` | {module['task']} | `{module['target']}` | {metric} |"
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in metadata["limitations"]["en"]]
    lines += [
        "",
        "This model card is informational. The system is not a medical device.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/activity_health_dataset.csv")
    parser.add_argument("--output", default="models")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.input)
    if "organ_screening_json" in data:
        data = data.drop(columns=["organ_screening_json"])
    validate_dataset(data)
    for name, spec in MODEL_SPECS.items():
        if spec["target"] not in data.columns:
            raise ValueError(f"{name}: missing target column {spec['target']}")
    data = build_features(data)
    train, validation, test = split_dataset(data)

    modules = {}
    for name, spec in MODEL_SPECS.items():
        model, validation_metrics = train_and_evaluate(name, train, validation)
        test_metrics = evaluate_on_test(
            model, test, spec["task"], spec["target"]
        )
        artifact = f"{name}.joblib"
        joblib.dump(model, output / artifact)
        modules[name] = {
            "task": spec["task"],
            "target": spec["target"],
            "artifact": artifact,
            "validation": validation_metrics,
            "test": test_metrics,
        }

    metadata = {
        "modelVersion": MODEL_VERSION,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": _dataset_summary(data),
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "features": ALL_FEATURES,
        "modules": modules,
        "locales": {
            code: {
                "title": "Machine learning FitSense"
                if code == "id"
                else "FitSense machine learning",
                "disclaimer": message("screening_only", code),
                "consult": message("consult", code),
                "organNote": message("organ_inferred", code),
            }
            for code in SUPPORTED_LOCALES
        },
        "limitations": LIMITATIONS,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (reports / "evaluation_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (reports / "model_card.md").write_text(_model_card(metadata), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
