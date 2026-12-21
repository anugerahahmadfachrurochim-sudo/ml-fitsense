"""Gym, fitness, and workout kinds must be scored, not rejected.

The mobile client can send every activity id in ``config.ACTIVITY_KINDS`` once
the catalog is expanded; the rules map the setting-specific ids onto a
scorable sport.
"""

import pytest

from src.config import ACTIVITY_ALIASES
from src.services.service import analyze

SCORABLE = (
    "fitness",
    "gym",
    "home_workout",
    "jogging",
    "running",
    "cycling",
    "walking",
) + tuple(ACTIVITY_ALIASES)


@pytest.mark.parametrize("activity", SCORABLE)
def test_workout_kinds_are_supported_and_scored(activity: str) -> None:
    result = analyze(
        {
            "activity_kind": activity,
            "duration_minutes": 30,
            "average_heart_rate": 130,
            "body_weight_kg": 70,
            "height_cm": 170,
            "observed_at": "2026-12-20T10:00:00+00:00",
        },
        locale="id",
    )

    fitness = result["result"]["fitness"]
    assert fitness["activityKind"] != "unknown"
    assert fitness["intensity"] in {"light", "moderate", "vigorous"}
    assert result["rejectedInputs"] == []


def test_alias_classifies_as_its_base_sport() -> None:
    result = analyze(
        {"activity_kind": "outdoor_running", "average_heart_rate": 150},
        locale="en",
    )

    assert result["result"]["fitness"]["activityKind"] == "running"
