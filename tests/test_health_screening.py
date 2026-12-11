from datetime import datetime, timedelta, timezone

from src.health_screening import (
    RULE_VERSION,
    classify_blood_pressure,
    classify_glucose,
    classify_hemoglobin,
    classify_oxygen_saturation,
    classify_temperature,
    screen_health,
)
from src.localization import MESSAGES, message


def test_health_screening_calculates_bmi_and_ideal_weight():
    result = screen_health({
        "height_cm": 170, "body_weight_kg": 70,
        "systolic_bp": 120, "diastolic_bp": 80,
        "resting_heart_rate": 65, "fasting_glucose_mg_dl": 90,
        "hba1c_percent": 5.2, "symptom_risk_level": "low",
    })
    assert 18.5 <= result.bmi < 25
    assert result.ideal_weight_min_kg < result.ideal_weight_max_kg
    assert result.bmi_category == "ideal"


def test_blood_pressure_bands_and_crisis_flag():
    assert classify_blood_pressure(115, 75) == "normal"
    assert classify_blood_pressure(85, 55) == "hypotension"
    assert classify_blood_pressure(125, 75) == "elevated"
    assert classify_blood_pressure(135, 85) == "stage_1"
    assert classify_blood_pressure(185, 125) == "crisis"

    result = screen_health({"systolic_bp": 185, "diastolic_bp": 125})
    assert result.cardiovascular_flag is True
    assert "safety_urgent_consultation" in result.safety_flag_keys


def test_vital_bands_for_oxygen_temperature_glucose_hemoglobin():
    assert classify_oxygen_saturation(86) == "critical"
    assert classify_oxygen_saturation(93) == "borderline"
    assert classify_oxygen_saturation(98) == "normal"
    assert classify_temperature(34.0) == "low"
    assert classify_temperature(38.0) == "fever"
    assert classify_temperature(41.0) == "critical"
    assert classify_glucose(60) == "low"
    assert classify_glucose(90) == "normal"
    assert classify_glucose(110) == "prediabetes"
    assert classify_glucose(140) == "high"
    assert classify_glucose(320) == "very_high"
    assert classify_hemoglobin(10.0) == "low"
    assert classify_hemoglobin(14.0, "female") == "normal"
    assert classify_hemoglobin(18.0) == "high"


def test_critical_vitals_raise_safety_flags():
    result = screen_health({
        "spo2_percent": 85,
        "body_temperature_c": 41.0,
        "fasting_glucose_mg_dl": 320,
        "hba1c_percent": 9.0,
    })
    assert result.metabolic_flag is True
    assert "safety_urgent_consultation" in result.safety_flag_keys
    bands = dict(result.vitals)
    assert bands["oxygenSaturation"]["band"] == "critical"
    assert bands["bodyTemperature"]["band"] == "critical"
    assert bands["fastingGlucose"]["band"] == "very_high"


def test_symptoms_map_to_body_systems_and_red_flags():
    result = screen_health({
        "symptoms": ["chest_pain", "cough", "headache"],
    })
    systems = dict(result.symptoms_by_system)
    assert "cardiovascular" in systems
    assert "respiratory" in systems
    assert "nervous" in systems
    assert "chest_pain" in result.red_flags
    assert result.symptom_risk == "urgent"


def test_emergency_red_flag_is_explicit():
    result = screen_health({"symptoms": ["slurred_speech", "one_sided_weakness"]})
    assert result.symptom_risk == "emergency"
    assert "safety_emergency_red_flag" in result.safety_flag_keys
    assert set(result.emergency_flags) == {"slurred_speech", "one_sided_weakness"}


def test_mental_health_red_flag_adds_support_key():
    result = screen_health({"symptoms": ["suicidal_thoughts"]})
    assert "safety_mental_health_support" in result.safety_flag_keys
    assert result.symptom_risk == "emergency"


def test_flat_boolean_symptom_fields_are_supported():
    result = screen_health({"chest_pain": True, "fever": True, "cough": False})
    systems = dict(result.symptoms_by_system)
    assert "cardiovascular" in systems
    assert "immune" in systems
    assert "cough" not in str(systems)


def test_out_of_range_values_are_rejected_not_clamped():
    result = screen_health({"height_cm": 999, "spo2_percent": 140, "heart_rate": 400})
    assert result.status == "invalid"
    assert "out_of_range_height_cm" in result.rejected_inputs
    assert "out_of_range_spo2_percent" in result.rejected_inputs
    assert "out_of_range_heart_rate" in result.rejected_inputs
    assert result.vitals == ()


def test_malformed_types_are_rejected():
    result = screen_health({"height_cm": "tinggi", "body_weight_kg": True})
    assert result.status == "invalid"
    assert "invalid_type_height_cm" in result.rejected_inputs
    assert "invalid_type_body_weight_kg" in result.rejected_inputs


def test_conflicting_blood_pressure_is_rejected():
    result = screen_health({"systolic_bp": 80, "diastolic_bp": 120})
    assert "conflicting_blood_pressure" in result.rejected_inputs
    assert dict(result.vitals).get("bloodPressure") is None


def test_empty_observation_abstains():
    result = screen_health({})
    assert result.status == "insufficient_data"
    assert result.confidence <= 0.25


def test_stale_observation_is_marked_stale():
    old = datetime.now(timezone.utc) - timedelta(days=90)
    result = screen_health({
        "heart_rate": 80,
        "source": "wearable",
        "observed_at": old.isoformat(),
    })
    assert result.status == "stale"
    assert "limitation_stale_data" in result.limitation_keys


def test_result_envelope_is_bilingual_and_bounded():
    result = screen_health({
        "height_cm": 175, "body_weight_kg": 70, "heart_rate": 70,
        "source": "manual", "observed_at": datetime.now(timezone.utc).isoformat(),
    })
    indonesian = result.to_dict("id")
    english = result.to_dict("en")
    assert indonesian["ruleVersion"] == RULE_VERSION
    assert indonesian["warnings"][0] != english["warnings"][0]
    assert "limitation_screening_not_diagnosis" in indonesian["limitationKeys"]
    assert "limitation_organ_systems_inferred" in indonesian["limitationKeys"]
    assert 0.0 <= indonesian["confidence"] <= 1.0


def test_every_localized_key_exists_in_both_languages():
    assert set(MESSAGES["id"]) == set(MESSAGES["en"])
    for key in MESSAGES["id"]:
        assert message(key, "id") != key
        assert message(key, "en") != key
