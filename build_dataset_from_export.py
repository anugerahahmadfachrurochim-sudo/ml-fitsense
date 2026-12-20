"""Turn real FitSense app exports into ML dataframe rows.

The mobile app's "Export data" feature produces one JSON bundle per user
(profile, activities, cached server payloads, ...). This script reads those
bundles and writes a CSV containing only values that were actually recorded -
no synthetic rows and no invented measurements - and reports how much of the
model feature schema the exports cover, so real data can replace the
synthetic bootstrap dataset as it accumulates.
"""

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.config import FEATURES, TARGETS


def _parse_datetime(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _age(birth_date, today):
    if birth_date is None:
        return None
    return (
        today.year
        - birth_date.year
        - ((today.month, today.day) < (birth_date.month, birth_date.day))
    )


def profile_fields(profile):
    """Map an exported ProfileDraft to model features."""
    if not isinstance(profile, dict):
        profile = {}
    birth = _parse_datetime(profile.get("birthDate"))
    gender = profile.get("gender")
    return {
        "body_weight_kg": profile.get("weightKg"),
        "height_cm": profile.get("heightCm"),
        "age_years": _age(birth, date.today()) if birth else None,
        "sex": gender if gender in ("male", "female") else "other",
    }


def _clean(row):
    """Drop keys whose value is None/empty so the CSV stays honest."""
    return {key: value for key, value in row.items() if value not in (None, "")}


def export_rows(export):
    sections = export.get("sections") or {}
    profile = profile_fields(sections.get("profile"))
    rows = []

    activity_overview = sections.get("activity") or {}
    for record in activity_overview.get("activities") or []:
        if not isinstance(record, dict):
            continue
        rows.append(
            _clean(
                {
                    **profile,
                    "source": "app_activity",
                    "activity_kind": record.get("kind") or record.get("activityType"),
                    "duration_minutes": record.get("durationMinutes"),
                    "average_heart_rate": record.get("averageHeartRate"),
                    "calories": record.get("calories"),
                    "recorded_at": record.get("startedAt"),
                }
            )
        )

    server = sections.get("serverData") or {}
    for resource, payload in server.items():
        data = payload.get("data") if isinstance(payload, dict) else None
        if resource.startswith("health") and isinstance(data, dict):
            rows.append(
                _clean(
                    {
                        **profile,
                        "source": f"server:{resource}",
                        "average_heart_rate": data.get("averageHeartRate"),
                        "resting_heart_rate": data.get("restingHeartRate"),
                        "systolic_bp": data.get("systolic"),
                        "diastolic_bp": data.get("diastolic"),
                        "spo2_percent": data.get("oxygenSaturation"),
                    }
                )
            )
        elif resource.startswith("body_metrics") and isinstance(data, list):
            for metric in data:
                if not isinstance(metric, dict):
                    continue
                rows.append(
                    _clean(
                        {
                            **profile,
                            "source": "server:body_metrics",
                            "body_weight_kg": metric.get("weightKg") or profile.get("body_weight_kg"),
                            "body_fat_percent": metric.get("bodyFatPercent"),
                            "waist_cm": metric.get("waistCm"),
                            "recorded_at": metric.get("measuredAt"),
                        }
                    )
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "exports", nargs="+", help="Export JSON files or folders containing them"
    )
    parser.add_argument("--output", default="data/real_dataset.csv")
    args = parser.parse_args()

    files = []
    for entry in map(Path, args.exports):
        if entry.is_dir():
            files.extend(sorted(entry.rglob("*.json")))
        else:
            files.append(entry)

    rows = []
    used = 0
    for path in files:
        try:
            export = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(export, dict) or "sections" not in export:
            continue
        used += 1
        rows.extend(export_rows(export))

    if not rows:
        print("No usable rows found in the given exports.")
        return

    frame = pd.DataFrame(rows)
    # Only keep columns that carry real values somewhere.
    frame = frame.dropna(axis=1, how="all")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    covered = sorted(set(frame.columns) & set(FEATURES))
    missing = sorted(set(FEATURES) - set(frame.columns))
    targets = sorted(set(frame.columns) & set(TARGETS))
    print(f"Read {used} export(s) and wrote {len(frame)} rows to {output}")
    print(f"Feature coverage: {len(covered)}/{len(FEATURES)}")
    if missing:
        print("Missing features:", ", ".join(missing))
    print("Targets available for training:", ", ".join(targets) or "none")


if __name__ == "__main__":
    main()
