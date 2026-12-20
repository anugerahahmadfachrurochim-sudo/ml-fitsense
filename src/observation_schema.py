"""Canonical observation model shared by ML, backend and mobile.

One validated shape covers body metrics, vitals, labs, symptoms, activity,
source, timestamp, and profile. Rejections carry stable reason keys; invalid
values are never coerced into valid measurements.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from math import isfinite

from .health_screening import SUPPORTED_RANGES, SYMPTOM_CATALOG

SOURCES = (
    "manual",
    "sensor",
    "wearable",
    "gps",
    "strava",
    "glucometer",
    "ecg",
    "lab",
    "integration",
)
PROFILES = ("general", "athlete", "older_adult", "chronic_condition")
ACTIVITIES = (
    "fitness",
    "gym",
    "home_workout",
    "jogging",
    "running",
    "cycling",
    "walking",
)
SEXES = ("male", "female", "other", "unknown")

MAX_FUTURE_SKEW = timedelta(hours=1)


@dataclass(frozen=True)
class FieldSpec:
    unit: str
    minimum: float
    maximum: float


def _spec(unit: str, minimum: float, maximum: float) -> FieldSpec:
    return FieldSpec(unit=unit, minimum=minimum, maximum=maximum)


OBSERVATION_FIELDS: dict[str, FieldSpec] = {
    # Body metrics
    "height_cm": _spec("cm", 80, 250),
    "body_weight_kg": _spec("kg", 10, 400),
    "waist_cm": _spec("cm", 30, 250),
    "body_fat_percent": _spec("%", 1, 75),
    "age_years": _spec("years", 0, 120),
    # Vitals
    "heart_rate": _spec("bpm", 20, 250),
    "average_heart_rate": _spec("bpm", 20, 250),
    "resting_heart_rate": _spec("bpm", 20, 200),
    "pulse_rate_bpm": _spec("bpm", 20, 250),
    "heart_rate_variability_ms": _spec("ms", 0, 500),
    "systolic_bp": _spec("mmHg", 40, 300),
    "diastolic_bp": _spec("mmHg", 20, 200),
    "spo2_percent": _spec("%", 50, 100),
    "body_temperature_c": _spec("celsius", 30, 45),
    # Labs
    "fasting_glucose_mg_dl": _spec("mg/dL", 20, 700),
    "hba1c_percent": _spec("%", 3, 20),
    "total_cholesterol_mg_dl": _spec("mg/dL", 50, 800),
    "hemoglobin_g_dl": _spec("g/dL", 2, 25),
    # Lifestyle / session
    "sleep_hours": _spec("hours", 0, 24),
    "duration_minutes": _spec("minutes", 0, 24 * 60),
    "distance_km": _spec("km", 0, 1000),
    "calories": _spec("kcal", 0, 20000),
}

# Fields whose ranges already live in health_screening stay in sync with it.
for _name, (_low, _high) in SUPPORTED_RANGES.items():
    if _name in OBSERVATION_FIELDS:
        OBSERVATION_FIELDS[_name] = _spec(
            OBSERVATION_FIELDS[_name].unit, _low, _high
        )


@dataclass(frozen=True)
class Observation:
    values: dict[str, float] = field(default_factory=dict)
    symptoms: tuple[str, ...] = ()
    source: str | None = None
    observed_at: datetime | None = None
    profile: str = "general"
    sex: str = "unknown"
    activity_kind: str | None = None
    rejected: tuple[tuple[str, str], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.values and not self.symptoms

    def to_dict(self) -> dict:
        return {
            **self.values,
            "symptoms": list(self.symptoms),
            "source": self.source,
            "observed_at": self.observed_at.isoformat()
            if self.observed_at
            else None,
            "profile": self.profile,
            "sex": self.sex,
            "activity_kind": self.activity_kind,
        }


def _parse_number(name: str, raw: object, spec: FieldSpec) -> tuple[float | None, str | None]:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"invalid_type_{name}"
    value = float(raw)
    if not isfinite(value):
        return None, f"invalid_number_{name}"
    if not spec.minimum <= value <= spec.maximum:
        return None, f"out_of_range_{name}"
    return value, None


def _parse_timestamp(raw: object, now: datetime) -> tuple[datetime | None, str | None]:
    if not isinstance(raw, str) or not raw.strip():
        return None, "invalid_observed_at"
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None, "invalid_observed_at"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    if parsed - now > MAX_FUTURE_SKEW:
        return None, "future_observed_at"
    return parsed, None


def _collect_symptoms(payload: dict) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
    found: list[str] = []
    rejected: list[tuple[str, str]] = []
    raw = payload.get("symptoms")
    if isinstance(raw, (list, tuple, set)):
        found.extend(str(item).strip().lower() for item in raw)
    elif isinstance(raw, dict):
        found.extend(str(key).strip().lower() for key, value in raw.items() if value)
    elif raw is not None:
        rejected.append(("symptoms", "invalid_type_symptoms"))
    for symptom_id in SYMPTOM_CATALOG:
        if payload.get(symptom_id) is True:
            found.append(symptom_id)
    seen: set[str] = set()
    ordered: list[str] = []
    for symptom_id in found:
        if symptom_id in SYMPTOM_CATALOG:
            if symptom_id not in seen:
                seen.add(symptom_id)
                ordered.append(symptom_id)
        else:
            rejected.append((f"symptom_{symptom_id}", "unknown_symptom"))
    return tuple(ordered), rejected


def parse_observation(
    payload: dict,
    *,
    now: datetime | None = None,
    default_profile: str = "general",
) -> Observation:
    """Validate one raw observation payload without ever raising."""
    current = now or datetime.now(timezone.utc)
    values: dict[str, float] = {}
    rejected: list[tuple[str, str]] = []

    for name, spec in OBSERVATION_FIELDS.items():
        raw = payload.get(name)
        if raw is None:
            continue
        value, reason = _parse_number(name, raw, spec)
        if reason:
            rejected.append((name, reason))
        elif value is not None:
            values[name] = value

    if "systolic_bp" in values and "diastolic_bp" in values:
        if values["systolic_bp"] <= values["diastolic_bp"]:
            rejected.append(("blood_pressure", "conflicting_blood_pressure"))
            values.pop("systolic_bp")
            values.pop("diastolic_bp")

    symptoms, symptom_rejections = _collect_symptoms(payload)
    rejected.extend(symptom_rejections)

    source_raw = payload.get("source")
    source: str | None = None
    if source_raw is None:
        pass
    elif not isinstance(source_raw, str):
        rejected.append(("source", "invalid_type_source"))
    elif source_raw.strip().lower() in SOURCES:
        source = source_raw.strip().lower()
    else:
        rejected.append(("source", "unknown_source"))

    observed_at: datetime | None = None
    if payload.get("observed_at") is not None:
        observed_at, reason = _parse_timestamp(payload["observed_at"], current)
        if reason:
            rejected.append(("observed_at", reason))

    profile_raw = payload.get("profile")
    profile = default_profile
    if profile_raw is not None:
        if isinstance(profile_raw, str) and profile_raw.strip().lower() in PROFILES:
            profile = profile_raw.strip().lower()
        else:
            rejected.append(("profile", "unknown_profile"))

    sex = "unknown"
    sex_raw = payload.get("sex")
    if sex_raw is not None:
        if isinstance(sex_raw, str) and sex_raw.strip().lower() in SEXES:
            sex = sex_raw.strip().lower()
        else:
            rejected.append(("sex", "unknown_sex"))

    activity: str | None = None
    activity_raw = payload.get("activity_kind")
    if activity_raw is not None:
        if (
            isinstance(activity_raw, str)
            and activity_raw.strip().lower() in ACTIVITIES
        ):
            activity = activity_raw.strip().lower()
        else:
            rejected.append(("activity_kind", "unsupported_activity_kind"))

    return Observation(
        values=values,
        symptoms=symptoms,
        source=source,
        observed_at=observed_at,
        profile=profile,
        sex=sex,
        activity_kind=activity,
        rejected=tuple(rejected),
    )


def unit_catalog() -> dict[str, str]:
    """Stable field -> unit map for clients that render input forms."""
    return {name: spec.unit for name, spec in OBSERVATION_FIELDS.items()}
