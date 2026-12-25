"""Explainable, non-diagnostic fitness and health baseline rules."""

from dataclasses import dataclass

from ..config import ACTIVITY_ALIASES, SPORTS
from ..data.data_quality import assess_observation_quality


@dataclass(frozen=True)
class FitnessRuleResult:
    activity_kind: str
    intensity: str
    data_quality: str
    status: str
    explanation_keys: tuple[str, ...]
    limitation_keys: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "activityKind": self.activity_kind,
            "intensity": self.intensity,
            "dataQuality": self.data_quality,
            "status": self.status,
            "explanationKeys": list(self.explanation_keys),
            "limitationKeys": list(self.limitation_keys),
        }


def _first_number(observation: dict, *names: str) -> float | None:
    for name in names:
        value = observation.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def classify_activity(observation: dict) -> FitnessRuleResult:
    activity = str(observation.get("activity_kind", "")).strip().lower()
    activity = ACTIVITY_ALIASES.get(activity, activity)
    supported = set(SPORTS)
    quality = assess_observation_quality(observation)
    if activity not in supported:
        return FitnessRuleResult(
            activity_kind="unknown",
            intensity="unknown",
            data_quality=quality.quality,
            status="insufficient_data",
            explanation_keys=("activity_kind_unavailable",),
            limitation_keys=("activity_requires_supported_activity_kind",),
        )

    heart_rate = _first_number(
        observation, "average_heart_rate", "heart_rate", "pulse_rate_bpm"
    )
    if heart_rate is None:
        intensity = "unknown"
    elif heart_rate < 100:
        intensity = "light"
    elif heart_rate < 140:
        intensity = "moderate"
    else:
        intensity = "vigorous"

    status = "stale" if quality.stale else "ok"
    return FitnessRuleResult(
        activity_kind=activity,
        intensity=intensity,
        data_quality=quality.quality,
        status=status,
        explanation_keys=("deterministic_activity_baseline",),
        limitation_keys=("fitness_signal_not_medical_diagnosis",),
    )
