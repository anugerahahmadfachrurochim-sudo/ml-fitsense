"""JSON-in/JSON-out intelligence service consumed by the backend adapter.

Combines the deterministic fitness baseline and the health screening into one
stable envelope. Medical output stays rules-only: no model artifact can
override the deterministic screening here.
"""

from datetime import datetime, timezone

from ..contracts import QUALITY_RANK as _QUALITY, STATUS_SEVERITY as _SEVERITY
from ..domain.fitness_rules import classify_activity
from ..domain.health_screening import screen_health
from ..localization import SUPPORTED_LOCALES
from ..domain.observation_schema import Observation, parse_observation

SERVICE_VERSION = "intelligence-service-v1"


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

    # The activity baseline only applies when an activity was reported. A
    # health-only screening must not be marked insufficient by its absence.
    statuses = [health.status]
    confidence = health.confidence
    if observation.activity_kind:
        statuses.append(fitness.status)
        confidence = min(confidence, 0.55 if fitness.status == "ok" else 0.25)
    status = _worst_status(statuses)
    confidence = round(confidence, 2)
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


_SYMPTOM_FEATURES = frozenset(
    {
        "chest_pain",
        "shortness_of_breath",
        "dizziness",
        "fatigue",
        "palpitations",
        "cough",
        "fever",
        "swelling",
        "abdominal_pain",
        "headache",
        "joint_pain",
        "thirst_excess",
        "frequent_urination",
    }
)


def _model_activity(observation: Observation) -> dict:
    """Flatten one validated observation into model feature columns."""
    activity = dict(observation.values)
    for symptom in observation.symptoms:
        if symptom in _SYMPTOM_FEATURES:
            activity[symptom] = 1
    activity["symptom_count"] = len(observation.symptoms)
    if observation.sex != "unknown":
        activity["sex"] = observation.sex
    if observation.activity_kind:
        activity["activity_kind"] = observation.activity_kind
    return activity


def _model_section(
    observation: Observation, locale: str, predictor
) -> dict:
    """Trained-model predictions, kept apart from the rules-only screening."""
    report = predictor.predict(_model_activity(observation), locale=locale)
    return {
        "modelVersion": report.get("modelVersion"),
        "predictions": report.get("predictions", {}),
        "recommendations": report.get("recommendations", []),
        "disclaimer": report.get("disclaimer"),
        "locale": report.get("locale", locale),
    }


def analyze(
    payload: dict,
    *,
    locale: str = "id",
    now: datetime | None = None,
    predictor=None,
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
    envelope = _envelope(observation, locale)
    if predictor is not None:
        envelope["models"] = _model_section(observation, locale, predictor)
    return envelope
