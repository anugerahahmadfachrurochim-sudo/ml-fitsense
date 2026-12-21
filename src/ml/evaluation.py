"""Aggregate, profile-aware evaluation with calibration and abstention.

Small subgroups are never released as a stable estimate. Medical model
release requires low calibration error and explicit abstention reporting.
"""

from dataclasses import dataclass

DEFAULT_MIN_CELL_SIZE = 30
DEFAULT_MAX_CALIBRATION_ERROR = 0.10


@dataclass(frozen=True)
class EvaluationCell:
    profile: str
    samples: int
    accuracy: float
    abstention_rate: float
    calibration_error: float
    released: bool


def expected_calibration_error(
    confidences: list[float],
    outcomes: list[bool],
    bins: int = 10,
) -> float:
    """Expected calibration error over equal-width confidence bins."""
    if not confidences or len(confidences) != len(outcomes):
        return 0.0
    total = len(confidences)
    error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        members = [
            (confidence, outcome)
            for confidence, outcome in zip(confidences, outcomes)
            if low <= confidence < high or (index == bins - 1 and confidence == 1.0)
        ]
        if not members:
            continue
        average_confidence = sum(item[0] for item in members) / len(members)
        hits = sum(1 for item in members if item[1])
        accuracy = hits / len(members)
        error += (len(members) / total) * abs(average_confidence - accuracy)
    return round(error, 4)


def evaluate_predictions(
    rows: list[dict],
    *,
    min_cell_size: int = DEFAULT_MIN_CELL_SIZE,
) -> dict:
    """Evaluate prediction rows grouped by profile.

    Each row: `profile`, `confidence` (0..1), `correct` (bool), `abstained`
    (bool). Aggregate accuracy ignores abstentions; abstention rate counts
    them separately.
    """
    cells: dict[str, list[dict]] = {}
    for row in rows:
        profile = str(row.get("profile", "general"))
        cells.setdefault(profile, []).append(row)

    evaluated: list[EvaluationCell] = []
    for profile, members in sorted(cells.items()):
        answered = [row for row in members if not row.get("abstained", False)]
        abstained = len(members) - len(answered)
        correct = sum(1 for row in answered if row.get("correct", False))
        accuracy = correct / len(answered) if answered else 0.0
        calibration = expected_calibration_error(
            [float(row.get("confidence", 0.0)) for row in answered],
            [bool(row.get("correct", False)) for row in answered],
        )
        evaluated.append(
            EvaluationCell(
                profile=profile,
                samples=len(members),
                accuracy=round(accuracy, 4),
                abstention_rate=round(abstained / len(members), 4),
                calibration_error=calibration,
                released=len(members) >= min_cell_size,
            )
        )

    answered_total = sum(
        1 for row in rows if not row.get("abstained", False)
    )
    correct_total = sum(
        1
        for row in rows
        if not row.get("abstained", False) and row.get("correct", False)
    )
    return {
        "samples": len(rows),
        "accuracy": round(correct_total / answered_total, 4)
        if answered_total
        else 0.0,
        "abstention_rate": round(
            (len(rows) - answered_total) / len(rows), 4
        )
        if rows
        else 0.0,
        "cells": [
            {
                "profile": cell.profile,
                "samples": cell.samples,
                "accuracy": cell.accuracy,
                "abstentionRate": cell.abstention_rate,
                "calibrationError": cell.calibration_error,
                "released": cell.released,
            }
            for cell in evaluated
        ],
    }


def release_gate(
    report: dict,
    *,
    max_calibration_error: float = DEFAULT_MAX_CALIBRATION_ERROR,
    required_profiles: tuple[str, ...] = (
        "general",
        "athlete",
        "older_adult",
        "chronic_condition",
    ),
) -> tuple[str, ...]:
    """Return stable blocking reasons; an empty tuple means releasable."""
    problems: list[str] = []
    cells = {cell["profile"]: cell for cell in report.get("cells", [])}
    for profile in required_profiles:
        cell = cells.get(profile)
        if cell is None:
            problems.append(f"missing_profile_{profile}")
        elif not cell["released"]:
            problems.append(f"unstable_cell_{profile}")
        elif cell["calibrationError"] > max_calibration_error:
            problems.append(f"calibration_above_limit_{profile}")
    return tuple(problems)
