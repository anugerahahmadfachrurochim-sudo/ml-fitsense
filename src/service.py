"""JSON-in/JSON-out intelligence service consumed by the backend adapter.

Combines the deterministic fitness baseline and the health screening into one
stable envelope. Medical output stays rules-only: no model artifact can
override the deterministic screening here.
"""

from datetime import datetime, timezone

from .fitness_rules import classify_activity
from .health_screening import screen_health
from .localization import SUPPORTED_LOCALES
from .observation_schema import Observation, parse_observation

SERVICE_VERSION = "intelligence-service-v1"

_SEVERITY = {"ok": 0, "stale": 1, "insufficient_data": 2, "invalid": 3, "error": 4}
_QUALITY = {"high": 0, "medium": 1, "low": 2, "insufficient": 3}


def _worst_status(statuses: list[str]) -> str:
    return max(statuses, key=lambda status: _SEVERITY.get(status, 4))


def _worst_quality(values: list[str]) -> str:
    return max(values, key=lambda value: _QUALITY.get(value, 3))


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _envelope(observation: Observation, locale: str) -> dict:
    locale = locale if locale in SUPPORTED_LOCALES else "id"
    fitness = classify_activity(observation.to_dict())
    health = screen_health(
        observation.to_dict(),
        locale=locale,
        profile={"profile": observation.profile},
        now=observation.observed_at,
    )
    health_payload = health.to_dict(locale)

    status = _worst_status([fitness.status, health.status])
    confidence = round(
        min(
            health.confidence,
            0.55 if fitness.status == "ok" else 0.25,
        ),
        2,
    )
    data_quality = _worst_quality([fitness.data_quality, health.data_quality])

    limitations = _dedupe(
        [
            *fitness.limitation_keys,
            *health.limitation_keys,
            "limitation_ml_not_validated_medical",
        ]
    )
    explanations = _dedupe(
        [
            *fitness.explanation_keys,
            *health.explanation_keys,
            "explanation_deterministic_rules",
        ]
    )

    return {
        "result": {
            "fitness": fitness.to_dict(),
            "health": health_payload["result"],
            "profile": observation.profile,
            "locale": locale,
        },
        "status": status,
        "confidence": confidence,
        "dataQuality": data_quality,
        "sources": [observation.source] if observation.source else [],
        "observedAt": observation.observed_at.isoformat()
        if observation.observed_at
        else None,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "modelVersion": None,
        "ruleVersion": SERVICE_VERSION,
        "explanationKeys": explanations,
        "limitationKeys": limitations,
        "safetyFlagKeys": list(health.safety_flag_keys),
        "warnings": health_payload["warnings"],
        "rejectedInputs": [
            {"field": name, "reason": reason}
            for name, reason in observation.rejected
        ],
        "locale": locale,
    }


def analyze(
    payload: dict,
    *,
    locale: str = "id",
    now: datetime | None = None,
) -> dict:
    """Validate one observation, then return a bounded intelligence result.

    Never raises for malformed user input. An empty or fully invalid payload
    abstains instead of producing a guessed result.
    """
    observation = parse_observation(payload, now=now)
    if observation.is_empty:
        status = "invalid" if observation.rejected else "insufficient_data"
        return {
            "result": {},
            "status": status,
            "confidence": 0.0,
            "dataQuality": "insufficient",
            "sources": [observation.source] if observation.source else [],
            "observedAt": observation.observed_at.isoformat()
            if observation.observed_at
            else None,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "modelVersion": None,
            "ruleVersion": SERVICE_VERSION,
            "explanationKeys": [],
            "limitationKeys": [
                "limitation_screening_not_diagnosis",
                "limitation_user_supplied_data",
            ],
            "safetyFlagKeys": [],
            "warnings": [],
            "rejectedInputs": [
                {"field": name, "reason": reason}
                for name, reason in observation.rejected
            ],
            "locale": locale if locale in SUPPORTED_LOCALES else "id",
        }
    return _envelope(observation, locale)
