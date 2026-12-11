"""Quality checks for user-supplied and sensor-derived observations."""

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite


@dataclass(frozen=True)
class QualityReport:
    quality: str
    score: float
    reasons: tuple[str, ...]
    stale: bool = False


def assess_observation_quality(
    observation: dict,
    *,
    now: datetime | None = None,
    max_age_hours: float = 24 * 30,
) -> QualityReport:
    reasons: list[str] = []
    source = str(observation.get("source", "")).strip()
    observed_at = observation.get("observed_at")
    score = 1.0

    if not source:
        reasons.append("missing_source")
        score -= 0.35
    if not observed_at:
        reasons.append("missing_observed_at")
        score -= 0.25
    else:
        try:
            parsed = datetime.fromisoformat(str(observed_at).replace("Z", "+00:00"))
            current = now or datetime.now(timezone.utc)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            age_hours = (current - parsed).total_seconds() / 3600
            if age_hours < -1:
                reasons.append("future_timestamp")
                score -= 0.3
            elif age_hours > max_age_hours:
                reasons.append("stale")
                score -= 0.35
        except (TypeError, ValueError):
            reasons.append("invalid_observed_at")
            score -= 0.35

    for key, value in observation.items():
        if key in {"source", "observed_at"} or value is None:
            continue
        if isinstance(value, (int, float)) and not isfinite(float(value)):
            reasons.append(f"invalid_{key}")
            score -= 0.25

    score = max(0.0, min(1.0, score))
    stale = "stale" in reasons
    quality = "high" if score >= 0.85 else "medium" if score >= 0.6 else "low" if score > 0 else "insufficient"
    return QualityReport(quality=quality, score=round(score, 3), reasons=tuple(reasons), stale=stale)
