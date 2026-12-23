"""Segment every FitSense activity and health row with K-Means.

Reads the same dataset as `train.py`, clusters rows on all engineered
features, and writes a model artifact plus a JSON/Markdown report that
describes each segment. The report is the point: a cluster number alone means
nothing until its profile is read.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import MODEL_VERSION
from src.data.data_schema import validate_dataset
from src.data.features import build_features
from src.ml.clustering import fit_segments, save_segments


def _segment_markdown(report: dict) -> str:
    lines = [
        "# FitSense Segmentation Report",
        "",
        f"- Version: `{report['modelVersion']}`",
        f"- Generated: {report['generatedAt']}",
        f"- Rows: {report['metrics']['rows']}",
        f"- Features: {report['metrics']['features']}",
        f"- Clusters: {report['metrics']['clusters']}",
        f"- Silhouette: {report['metrics']['silhouette']}",
        "",
        "A segment is a descriptive group, not a diagnosis.",
        "",
        "| Cluster | Share | Wellness | BMI | Symptoms | Top activity | Calories |",
        "|---|---|---|---|---|---|---|",
    ]
    for segment in report["segments"]:
        means = segment["numericMeans"]
        activity = ", ".join(
            item["value"] for item in segment["categories"]["activity_kind"][:2]
        )
        calories = segment.get("context", {}).get("calories", "-")
        lines.append(
            f"| {segment['cluster']} | {segment['share']:.1%} | "
            f"{means.get('wellness_index', 0):.1f} | "
            f"{means.get('bmi', 0):.1f} | "
            f"{means.get('symptom_burden', 0):.1f} | "
            f"{activity} | {calories} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/activity_health_dataset.csv")
    parser.add_argument("--output", default="models")
    parser.add_argument("--reports", default="reports")
    parser.add_argument(
        "--clusters",
        type=int,
        default=None,
        help="Number of segments; omit to pick k by silhouette.",
    )
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.input)
    if "organ_screening_json" in data:
        data = data.drop(columns=["organ_screening_json"])
    validate_dataset(data, require_targets=False)
    data = build_features(data)

    result = fit_segments(data, clusters=args.clusters)
    report = {
        "modelVersion": MODEL_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": {"rows": len(data), "source": Path(args.input).name},
        **result.to_dict(),
    }

    save_segments(result, output / "segments.joblib")
    (reports / "segmentation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (reports / "segmentation_report.md").write_text(
        _segment_markdown(report), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "clusters": result.metrics["clusters"],
                "silhouette": result.metrics["silhouette"],
                "segments": [
                    {"cluster": item["cluster"], "size": item["size"]}
                    for item in result.profiles
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
