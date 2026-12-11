"""Explainable, non-diagnostic health screening.

Covers body metrics (BMI, healthy-weight range), vital signs (heart rate,
pulse, blood pressure, oxygen saturation, temperature), common labs (fasting
glucose, HbA1c, total cholesterol, hemoglobin) and a symptom catalog mapped
to body systems.

Every output is a screening signal derived only from supplied observations.
It is never a diagnosis, a direct organ examination, or a treatment decision.
Missing, malformed, stale or conflicting data is rejected or abstained on -
values are never invented.
"""

from dataclasses import dataclass
from datetime import datetime

from .data_quality import assess_observation_quality
from .localization import message

RULE_VERSION = "health-screening-v1"

# Plausible physiological ranges. Values outside these are treated as invalid
# input (unit errors or sensor faults), never clamped into a valid reading.
SUPPORTED_RANGES = {
    "height_cm": (80.0, 250.0),
    "body_weight_kg": (10.0, 400.0),
    "heart_rate": (20.0, 250.0),
    "average_heart_rate": (20.0, 250.0),
    "resting_heart_rate": (20.0, 200.0),
    "pulse_rate_bpm": (20.0, 250.0),
    "systolic_bp": (40.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "spo2_percent": (50.0, 100.0),
    "body_temperature_c": (30.0, 45.0),
    "fasting_glucose_mg_dl": (20.0, 700.0),
    "hba1c_percent": (3.0, 20.0),
    "total_cholesterol_mg_dl": (50.0, 800.0),
    "hemoglobin_g_dl": (2.0, 25.0),
}

ORGAN_SYSTEMS = (
    "cardiovascular",
    "respiratory",
    "nervous",
    "digestive",
    "musculoskeletal",
    "skin",
    "urinary",
    "endocrine",
    "immune",
    "mental",
    "eyes_ears",
    "reproductive",
)


@dataclass(frozen=True)
class SymptomSignal:
    system: str
    organ: str
    red_flag: bool = False
    emergency: bool = False


# Stable symptom ids shared with backend/mobile. `organ` is a descriptive key;
# it is a screening association, not a claim of organ inspection.
SYMPTOM_CATALOG = {
    # General / immune
    "fever": SymptomSignal("immune", "whole_body"),
    "fatigue": SymptomSignal("immune", "whole_body"),
    "night_sweats": SymptomSignal("immune", "whole_body"),
    "loss_of_appetite": SymptomSignal("digestive", "whole_body"),
    "weight_loss": SymptomSignal("endocrine", "metabolism"),
    "weight_gain": SymptomSignal("endocrine", "metabolism"),
    # Nervous
    "headache": SymptomSignal("nervous", "brain"),
    "dizziness": SymptomSignal("nervous", "brain_inner_ear"),
    "confusion": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    "seizure": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    "vision_changes": SymptomSignal("eyes_ears", "eyes"),
    "blurred_vision": SymptomSignal("eyes_ears", "eyes"),
    "numbness": SymptomSignal("nervous", "peripheral_nerves"),
    "tremor": SymptomSignal("nervous", "brain"),
    "memory_loss": SymptomSignal("nervous", "brain"),
    "slurred_speech": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    "one_sided_weakness": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    "severe_headache": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    "unresponsive": SymptomSignal("nervous", "brain", red_flag=True, emergency=True),
    # Cardiovascular
    "chest_pain": SymptomSignal("cardiovascular", "heart", red_flag=True),
    "chest_tightness": SymptomSignal("cardiovascular", "heart", red_flag=True),
    "palpitations": SymptomSignal("cardiovascular", "heart"),
    "irregular_heartbeat": SymptomSignal("cardiovascular", "heart"),
    "fainting": SymptomSignal("cardiovascular", "heart_brain", red_flag=True),
    "leg_swelling": SymptomSignal("cardiovascular", "heart_kidneys"),
    # Respiratory
    "shortness_of_breath": SymptomSignal("respiratory", "lungs", red_flag=True),
    "cough": SymptomSignal("respiratory", "lungs"),
    "sore_throat": SymptomSignal("respiratory", "throat"),
    "runny_nose": SymptomSignal("respiratory", "nose"),
    "nasal_congestion": SymptomSignal("respiratory", "nose"),
    "sneezing": SymptomSignal("respiratory", "nose"),
    "wheezing": SymptomSignal("respiratory", "lungs"),
    "phlegm": SymptomSignal("respiratory", "lungs"),
    "snoring": SymptomSignal("respiratory", "upper_airway"),
    # Digestive
    "nausea": SymptomSignal("digestive", "stomach"),
    "vomiting": SymptomSignal("digestive", "stomach"),
    "diarrhea": SymptomSignal("digestive", "intestines"),
    "constipation": SymptomSignal("digestive", "intestines"),
    "abdominal_pain": SymptomSignal("digestive", "abdomen"),
    "heartburn": SymptomSignal("digestive", "esophagus_stomach"),
    "bloating": SymptomSignal("digestive", "intestines"),
    "blood_in_stool": SymptomSignal("digestive", "intestines", red_flag=True),
    # Musculoskeletal
    "joint_pain": SymptomSignal("musculoskeletal", "joints"),
    "back_pain": SymptomSignal("musculoskeletal", "spine"),
    "neck_pain": SymptomSignal("musculoskeletal", "neck"),
    "knee_pain": SymptomSignal("musculoskeletal", "knee"),
    "muscle_weakness": SymptomSignal("musculoskeletal", "muscles"),
    "swelling_joint": SymptomSignal("musculoskeletal", "joints"),
    # Skin
    "rash": SymptomSignal("skin", "skin"),
    "itching": SymptomSignal("skin", "skin"),
    "dry_skin": SymptomSignal("skin", "skin"),
    "bruising": SymptomSignal("skin", "skin"),
    "hair_loss": SymptomSignal("skin", "hair"),
    # Urinary
    "burning_urination": SymptomSignal("urinary", "bladder"),
    "frequent_urination": SymptomSignal("urinary", "kidneys_bladder"),
    "urgency_urination": SymptomSignal("urinary", "bladder"),
    "blood_in_urine": SymptomSignal("urinary", "kidneys_bladder", red_flag=True),
    # Endocrine
    "excessive_thirst": SymptomSignal("endocrine", "pancreas_kidneys"),
    "slow_healing": SymptomSignal("endocrine", "metabolism"),
    "cold_intolerance": SymptomSignal("endocrine", "thyroid"),
    "heat_intolerance": SymptomSignal("endocrine", "thyroid"),
    # Eyes & ears
    "eye_pain": SymptomSignal("eyes_ears", "eyes"),
    "ear_pain": SymptomSignal("eyes_ears", "ears"),
    "hearing_loss": SymptomSignal("eyes_ears", "ears"),
    # Mental
    "anxiety": SymptomSignal("mental", "brain"),
    "insomnia": SymptomSignal("mental", "brain"),
    "depression": SymptomSignal("mental", "brain"),
    "mood_swings": SymptomSignal("mental", "brain"),
    "suicidal_thoughts": SymptomSignal("mental", "brain", red_flag=True),
    # Reproductive
    "pelvic_pain": SymptomSignal("reproductive", "pelvis"),
    "irregular_period": SymptomSignal("reproductive", "reproductive_system"),
    # Bleeding
    "heavy_bleeding": SymptomSignal("cardiovascular", "blood", red_flag=True, emergency=True),
}


def _numeric(observation: dict, key: str) -> tuple[float | None, str | None]:
    """Return a validated value and an optional stable rejection reason."""
    raw = observation.get(key)
    if raw is None:
        return None, None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"invalid_type_{key}"
    value = float(raw)
    low, high = SUPPORTED_RANGES[key]
    if not (low <= value <= high):
        return None, f"out_of_range_{key}"
    return value, None


def bmi(weight_kg: float, height_cm: float) -> float:
    meters = height_cm / 100.0
    return weight_kg / (meters * meters)


def bmi_category(value: float) -> str:
    if value <= 0:
        return "unknown"
    if value < 18.5:
        return "underweight"
    if value < 25.0:
        return "ideal"
    if value < 30.0:
        return "overweight"
    return "obese"


def ideal_weight_range(height_cm: float) -> tuple[float, float]:
    """Healthy-weight band for a height using BMI 18.5..=24.9."""
    meters = height_cm / 100.0
    return 18.5 * meters * meters, 24.9 * meters * meters


def classify_heart_rate(value: float, resting: bool = False) -> str:
    if resting:
        if value < 40:
            return "low"
        if value <= 60:
            return "normal"
        if value <= 80:
            return "elevated"
        return "high"
    if value < 40:
        return "low"
    if value <= 100:
        return "normal"
    if value <= 150:
        return "elevated"
    return "high"


def classify_blood_pressure(systolic: float, diastolic: float) -> str:
    """AHA-style bands plus a low-pressure band."""
    if systolic < 90 or diastolic < 60:
        return "hypotension"
    if systolic >= 180 or diastolic >= 120:
        return "crisis"
    if systolic >= 140 or diastolic >= 90:
        return "stage_2"
    if systolic >= 130 or diastolic >= 80:
        return "stage_1"
    if systolic >= 120:
        return "elevated"
    return "normal"


def classify_oxygen_saturation(value: float) -> str:
    if value < 88:
        return "critical"
    if value < 92:
        return "low"
    if value < 95:
        return "borderline"
    return "normal"


def classify_temperature(value: float) -> str:
    if value < 35.0:
        return "low"
    if value <= 37.5:
        return "normal"
    if value <= 38.5:
        return "fever"
    if value <= 40.0:
        return "high_fever"
    return "critical"


def classify_glucose(value: float) -> str:
    """Fasting blood glucose in mg/dL."""
    if value < 70:
        return "low"
    if value <= 99:
        return "normal"
    if value <= 125:
        return "prediabetes"
    if value <= 250:
        return "high"
    return "very_high"


def classify_hba1c(value: float) -> str:
    if value < 4.0:
        return "low"
    if value < 5.7:
        return "normal"
    if value < 6.5:
        return "prediabetes"
    if value < 8.0:
        return "high"
    return "very_high"


def classify_cholesterol(value: float) -> str:
    if value < 200:
        return "desirable"
    if value < 240:
        return "borderline"
    return "high"


def classify_hemoglobin(value: float, sex: str = "unknown") -> str:
    if sex == "female":
        low, high = 12.0, 15.5
    elif sex == "male":
        low, high = 13.0, 17.5
    else:
        low, high = 12.0, 17.5
    if value < low:
        return "low"
    if value > high:
        return "high"
    return "normal"


@dataclass(frozen=True)
class HealthScreening:
    # Backwards-compatible core fields.
    bmi: float
    bmi_category: str
    ideal_weight_min_kg: float
    ideal_weight_max_kg: float
    cardiovascular_flag: bool
    metabolic_flag: bool
    symptom_risk: str
    organ_systems: tuple[str, ...]
    warnings: tuple[str, ...]
    # Unified intelligence metadata.
    status: str = "ok"
    confidence: float = 0.0
    data_quality: str = "insufficient"
    vitals: tuple[tuple[str, dict], ...] = ()
    symptoms_by_system: tuple[tuple[str, tuple[str, ...]], ...] = ()
    red_flags: tuple[str, ...] = ()
    emergency_flags: tuple[str, ...] = ()
    explanation_keys: tuple[str, ...] = ()
    limitation_keys: tuple[str, ...] = ()
    safety_flag_keys: tuple[str, ...] = ()
    rejected_inputs: tuple[str, ...] = ()

    def to_dict(self, locale: str = "id") -> dict:
        warnings = [
            message("screening_only", locale),
            *self.warnings,
        ]
        return {
            "result": {
                "bmi": round(self.bmi, 2) if self.bmi else None,
                "bmiCategory": self.bmi_category,
                "idealWeightKg": {
                    "min": round(self.ideal_weight_min_kg, 1),
                    "max": round(self.ideal_weight_max_kg, 1),
                },
                "cardiovascularFlag": self.cardiovascular_flag,
                "metabolicFlag": self.metabolic_flag,
                "symptomRisk": self.symptom_risk,
                "organSystemsReviewed": list(self.organ_systems),
                "vitals": {key: value for key, value in self.vitals},
                "symptomsBySystem": {
                    system: list(signals)
                    for system, signals in self.symptoms_by_system
                },
                "redFlags": list(self.red_flags),
                "emergencyFlags": list(self.emergency_flags),
            },
            "status": self.status,
            "confidence": self.confidence,
            "dataQuality": self.data_quality,
            "modelVersion": None,
            "ruleVersion": RULE_VERSION,
            "explanationKeys": list(self.explanation_keys),
            "limitationKeys": list(self.limitation_keys),
            "safetyFlagKeys": list(self.safety_flag_keys),
            "warnings": warnings,
            "rejectedInputs": list(self.rejected_inputs),
        }


def _symptom_ids(observation: dict) -> list[str]:
    """Collect symptom ids from a list, dict of booleans, or flat flags."""
    found: list[str] = []
    raw = observation.get("symptoms")
    if isinstance(raw, (list, tuple, set)):
        found.extend(str(item) for item in raw)
    elif isinstance(raw, dict):
        found.extend(key for key, value in raw.items() if value)
    for symptom_id in SYMPTOM_CATALOG:
        if observation.get(symptom_id) is True:
            found.append(symptom_id)
    # Preserve order, drop duplicates and unknowns.
    seen: set[str] = set()
    ordered: list[str] = []
    for symptom_id in found:
        normalized = symptom_id.strip().lower()
        if normalized in SYMPTOM_CATALOG and normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return ordered


def screen_health(
    observation: dict,
    locale: str = "id",
    profile: dict | None = None,
    now: datetime | None = None,
) -> HealthScreening:
    """Screen one observation set. Never raises for malformed user data."""
    profile = profile or {}
    quality = assess_observation_quality(observation, now=now)
    rejected: list[str] = []

    height, reason = _numeric(observation, "height_cm")
    if reason:
        rejected.append(reason)
    weight, reason = _numeric(observation, "body_weight_kg")
    if reason:
        rejected.append(reason)

    bmi_value = 0.0
    category = "unknown"
    ideal_min = ideal_max = 0.0
    if height and weight:
        bmi_value = bmi(weight, height)
        category = bmi_category(bmi_value)
        ideal_min, ideal_max = ideal_weight_range(height)

    vitals: list[tuple[str, dict]] = []

    heart, reason = _numeric(observation, "heart_rate")
    if heart is None and reason is None:
        heart, reason = _numeric(observation, "average_heart_rate")
    if reason:
        rejected.append(reason)
    if heart is not None:
        band = classify_heart_rate(heart)
        vitals.append(("heartRate", {"value": heart, "unit": "bpm", "band": band}))

    resting, reason = _numeric(observation, "resting_heart_rate")
    if reason:
        rejected.append(reason)
    if resting is not None:
        band = classify_heart_rate(resting, resting=True)
        vitals.append(("restingHeartRate", {"value": resting, "unit": "bpm", "band": band}))

    pulse, reason = _numeric(observation, "pulse_rate_bpm")
    if reason:
        rejected.append(reason)
    if pulse is not None:
        band = classify_heart_rate(pulse)
        vitals.append(("pulseRate", {"value": pulse, "unit": "bpm", "band": band}))

    systolic, reason = _numeric(observation, "systolic_bp")
    if reason:
        rejected.append(reason)
    diastolic, reason = _numeric(observation, "diastolic_bp")
    if reason:
        rejected.append(reason)
    bp_category = "unknown"
    if systolic is not None and diastolic is not None:
        if systolic <= diastolic:
            rejected.append("conflicting_blood_pressure")
        else:
            bp_category = classify_blood_pressure(systolic, diastolic)
            vitals.append((
                "bloodPressure",
                {
                    "systolic": systolic,
                    "diastolic": diastolic,
                    "unit": "mmHg",
                    "band": bp_category,
                },
            ))

    spo2, reason = _numeric(observation, "spo2_percent")
    if reason:
        rejected.append(reason)
    spo2_status = "unknown"
    if spo2 is not None:
        spo2_status = classify_oxygen_saturation(spo2)
        vitals.append(("oxygenSaturation", {"value": spo2, "unit": "%", "band": spo2_status}))

    temperature, reason = _numeric(observation, "body_temperature_c")
    if reason:
        rejected.append(reason)
    temperature_status = "unknown"
    if temperature is not None:
        temperature_status = classify_temperature(temperature)
        vitals.append(("bodyTemperature", {"value": temperature, "unit": "celsius", "band": temperature_status}))

    glucose, reason = _numeric(observation, "fasting_glucose_mg_dl")
    if reason:
        rejected.append(reason)
    glucose_status = "unknown"
    if glucose is not None:
        glucose_status = classify_glucose(glucose)
        vitals.append(("fastingGlucose", {"value": glucose, "unit": "mg/dL", "band": glucose_status}))

    hba1c, reason = _numeric(observation, "hba1c_percent")
    if reason:
        rejected.append(reason)
    hba1c_status = "unknown"
    if hba1c is not None:
        hba1c_status = classify_hba1c(hba1c)
        vitals.append(("hba1c", {"value": hba1c, "unit": "%", "band": hba1c_status}))

    cholesterol, reason = _numeric(observation, "total_cholesterol_mg_dl")
    if reason:
        rejected.append(reason)
    if cholesterol is not None:
        vitals.append((
            "totalCholesterol",
            {"value": cholesterol, "unit": "mg/dL", "band": classify_cholesterol(cholesterol)},
        ))

    hemoglobin, reason = _numeric(observation, "hemoglobin_g_dl")
    if reason:
        rejected.append(reason)
    if hemoglobin is not None:
        sex = str(profile.get("sex") or observation.get("sex") or "unknown").lower()
        vitals.append((
            "hemoglobin",
            {"value": hemoglobin, "unit": "g/dL", "band": classify_hemoglobin(hemoglobin, sex)},
        ))

    symptom_ids = _symptom_ids(observation)
    by_system: dict[str, list[str]] = {}
    red_flags: list[str] = []
    emergency_flags: list[str] = []
    for symptom_id in symptom_ids:
        signal = SYMPTOM_CATALOG[symptom_id]
        by_system.setdefault(signal.system, []).append(symptom_id)
        if signal.red_flag:
            red_flags.append(symptom_id)
        if signal.emergency:
            emergency_flags.append(symptom_id)

    if "suicidal_thoughts" in symptom_ids:
        safety_extra = ["safety_mental_health_support"]
    else:
        safety_extra = []

    cardiovascular_flag = (
        bp_category in {"stage_2", "crisis"}
        or (resting is not None and resting >= 100)
        or (heart is not None and heart >= 180)
        or bool(set(red_flags) & {"chest_pain", "chest_tightness", "fainting", "heavy_bleeding"})
    )
    metabolic_flag = (
        (glucose is not None and glucose >= 126)
        or (hba1c is not None and hba1c >= 6.5)
        or category == "obese"
    )

    if emergency_flags or suicidal_thoughts_present(symptom_ids):
        symptom_risk = "emergency"
    elif red_flags:
        symptom_risk = "urgent"
    elif len(by_system) >= 3:
        symptom_risk = "elevated"
    elif symptom_ids:
        symptom_risk = "low"
    else:
        symptom_risk = "unknown"

    critical_vital = (
        bp_category == "crisis"
        or spo2_status == "critical"
        or temperature_status == "critical"
        or glucose_status == "very_high"
    )
    safety_flags: list[str] = []
    if emergency_flags:
        safety_flags.append("safety_emergency_red_flag")
    if critical_vital or red_flags:
        safety_flags.append("safety_urgent_consultation")
    safety_flags.extend(safety_extra)

    has_valid_data = bool(vitals) or bool(symptom_ids) or bmi_value > 0
    if not has_valid_data and rejected:
        status = "invalid"
    elif not has_valid_data:
        status = "insufficient_data"
    elif quality.quality == "insufficient":
        status = "insufficient_data"
    elif quality.stale:
        status = "stale"
    else:
        status = "ok"

    confidence_by_quality = {"high": 0.85, "medium": 0.65, "low": 0.35, "insufficient": 0.0}
    confidence = confidence_by_quality[quality.quality]
    if not vitals:
        confidence = min(confidence, 0.5)
    if status != "ok":
        confidence = min(confidence, 0.25)

    limitations = [
        "limitation_screening_not_diagnosis",
        "limitation_organ_systems_inferred",
        "limitation_user_supplied_data",
    ]
    if quality.stale:
        limitations.append("limitation_stale_data")

    warnings = [message("consult", locale)]
    if emergency_flags:
        warnings.append(message("emergency", locale))

    return HealthScreening(
        bmi=bmi_value,
        bmi_category=category,
        ideal_weight_min_kg=ideal_min,
        ideal_weight_max_kg=ideal_max,
        cardiovascular_flag=cardiovascular_flag,
        metabolic_flag=metabolic_flag,
        symptom_risk=symptom_risk,
        organ_systems=ORGAN_SYSTEMS,
        warnings=tuple(warnings),
        status=status,
        confidence=round(confidence, 2),
        data_quality=quality.quality,
        vitals=tuple(vitals),
        symptoms_by_system=tuple(
            (system, tuple(signals)) for system, signals in sorted(by_system.items())
        ),
        red_flags=tuple(red_flags),
        emergency_flags=tuple(emergency_flags),
        explanation_keys=(
            "explanation_bmi_reference_bands",
            "explanation_vital_reference_bands",
            "explanation_symptom_system_mapping",
            "explanation_deterministic_rules",
        ),
        limitation_keys=tuple(limitations),
        safety_flag_keys=tuple(safety_flags),
        rejected_inputs=tuple(rejected),
    )


def suicidal_thoughts_present(symptom_ids: list[str]) -> bool:
    return "suicidal_thoughts" in symptom_ids
