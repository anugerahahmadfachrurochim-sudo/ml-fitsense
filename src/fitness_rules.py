"""Explainable, non-diagnostic fitness and health baseline rules."""

from dataclasses import dataclass

from .data_quality import assess_observation_quality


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


def classify_activity(observation: dict) -> FitnessRuleResult:
    activity = str(observation.get("activity_kind", "")).strip().lower()
    supported = {
        "fitness",
        "gym",
        "home_workout",
        "jogging",
        "running",
        "cycling",
        "walking",
    }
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

    heart_rate = observation.get("average_heart_rate")
    if not isinstance(heart_rate, (int, float)):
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
