from datetime import datetime, timedelta, timezone

from src.domain.observation_schema import parse_observation, unit_catalog
from src.services.service import SERVICE_VERSION, analyze


def test_valid_observation_is_normalized():
    observation = parse_observation(
        {
            "height_cm": 175,
            "body_weight_kg": 70,
            "heart_rate": 78,
            "resting_heart_rate": 62,
            "systolic_bp": 120,
            "diastolic_bp": 80,
            "fasting_glucose_mg_dl": 92,
            "hba1c_percent": 5.2,
            "spo2_percent": 98,
            "symptoms": ["cough", "headache"],
            "source": "wearable",
            "profile": "athlete",
            "activity_kind": "running",
            "observed_at": "2026-12-11T10:00:00+00:00",
        }
    )

    assert observation.rejected == ()
    assert observation.values["height_cm"] == 175
    assert observation.values["systolic_bp"] == 120
    assert observation.symptoms == ("cough", "headache")
    assert observation.source == "wearable"
    assert observation.profile == "athlete"
    assert observation.activity_kind == "running"
    assert observation.observed_at is not None
    assert unit_catalog()["fasting_glucose_mg_dl"] == "mg/dL"


def test_invalid_values_are_rejected_with_stable_reasons():
    observation = parse_observation(
        {
            "height_cm": 999,
            "body_weight_kg": "heavy",
            "heart_rate": True,
            "spo2_percent": 140,
            "source": "psychic",
            "profile": "martian",
            "activity_kind": "teleporting",
            "symptoms": ["cough", "unknown_symptom"],
            "observed_at": "not-a-date",
        }
    )

    reasons = dict(observation.rejected)
    assert reasons["height_cm"] == "out_of_range_height_cm"
    assert reasons["body_weight_kg"] == "invalid_type_body_weight_kg"
    assert reasons["heart_rate"] == "invalid_type_heart_rate"
    assert reasons["spo2_percent"] == "out_of_range_spo2_percent"
    assert reasons["source"] == "unknown_source"
    assert reasons["profile"] == "unknown_profile"
    assert reasons["activity_kind"] == "unsupported_activity_kind"
    assert reasons["observed_at"] == "invalid_observed_at"
    assert ("symptom_unknown_symptom", "unknown_symptom") in observation.rejected
    assert observation.symptoms == ("cough",)
    assert observation.profile == "general"


def test_future_timestamp_is_rejected():
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    observation = parse_observation({"heart_rate": 70, "observed_at": future})
    assert ("observed_at", "future_observed_at") in observation.rejected


def test_conflicting_blood_pressure_is_rejected():
    observation = parse_observation({"systolic_bp": 70, "diastolic_bp": 110})
    assert ("blood_pressure", "conflicting_blood_pressure") in observation.rejected
    assert "systolic_bp" not in observation.values


def test_service_returns_a_combined_envelope():
    result = analyze(
        {
            "height_cm": 175,
            "body_weight_kg": 70,
            "heart_rate": 78,
            "systolic_bp": 120,
            "diastolic_bp": 80,
            "fasting_glucose_mg_dl": 92,
            "activity_kind": "walking",
            "source": "manual",
            "observed_at": datetime.now(timezone.utc).isoformat(),
        },
        locale="en",
    )

    assert result["status"] == "ok"
    assert result["ruleVersion"] == SERVICE_VERSION
    assert result["locale"] == "en"
    assert result["result"]["fitness"]["activityKind"] == "walking"
    assert result["result"]["health"]["bmi"] > 0
    assert "limitation_screening_not_diagnosis" in result["limitationKeys"]
    assert "limitation_ml_not_validated_medical" in result["limitationKeys"]
    assert result["modelVersion"] is None
    assert 0 <= result["confidence"] <= 1


def test_service_abstains_on_empty_payload():
    result = analyze({})
    assert result["status"] == "insufficient_data"
    assert result["confidence"] == 0
    assert result["result"] == {}
    assert result["dataQuality"] == "insufficient"


def test_service_reports_invalid_when_everything_is_rejected():
    result = analyze({"height_cm": 999, "heart_rate": 400})
    assert result["status"] == "invalid"
    assert {item["reason"] for item in result["rejectedInputs"]} == {
        "out_of_range_height_cm",
        "out_of_range_heart_rate",
    }


def test_service_raises_emergency_flag_for_red_flag_symptoms():
    result = analyze({"symptoms": ["slurred_speech"]})
    assert "safety_emergency_red_flag" in result["safetyFlagKeys"]
    assert result["result"]["health"]["symptomRisk"] == "emergency"


def test_service_warnings_are_bilingual():
    payload = {
        "heart_rate": 78,
        "source": "manual",
        "activity_kind": "walking",
    }
    indonesian = analyze(payload, locale="id")
    english = analyze(payload, locale="en")
    assert indonesian["warnings"][0] != english["warnings"][0]
    assert indonesian["result"]["fitness"]["intensity"] == "light"
