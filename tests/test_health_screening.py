from src.domain.health_screening import screen_health


BASE = {
    "height_cm": 170,
    "body_weight_kg": 70,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "resting_heart_rate": 65,
    "fasting_glucose_mg_dl": 90,
    "hba1c_percent": 5.2,
    "spo2_percent": 98,
    "body_temperature_c": 36.7,
    "hemoglobin_g_dl": 14,
    "sleep_hours": 7.5,
    "sex": "female",
}


def test_health_screening_calculates_bmi_and_ideal_weight():
    result = screen_health(BASE)
    assert 18.5 <= result.bmi < 25
    assert result.bmi_category == "ideal"
    assert result.ideal_weight_min_kg < result.ideal_weight_max_kg


def test_high_glucose_and_pressure_create_review_flags():
    result = screen_health(
        {
            **BASE,
            "systolic_bp": 150,
            "diastolic_bp": 96,
            "fasting_glucose_mg_dl": 140,
            "hba1c_percent": 7.1,
        }
    )
    assert result.flags["bloodPressure"] is True
    assert result.flags["glucose"] is True
    assert result.organ_screening["cardiovascular"]["status"] == "signal"
    assert result.organ_screening["metabolic"]["status"] == "signal"


def test_unreported_systems_are_marked_insufficient():
    result = screen_health(
        {"height_cm": 170, "body_weight_kg": 70},
        supplied={"height_cm", "body_weight_kg"},
    )
    assert result.organ_screening["neurological"]["status"] == "insufficient"
    assert result.organ_screening["cardiovascular"]["status"] == "insufficient"


def test_reported_normal_measurements_are_reference_not_insufficient():
    result = screen_health(BASE)
    assert result.organ_screening["respiratory"]["status"] == "reference"


def test_output_is_bilingual_and_carries_disclaimer():
    result = screen_health(BASE)
    indonesian = result.to_report("id")
    english = result.to_report("en")
    assert indonesian["bmiCategoryLabel"] != english["bmiCategoryLabel"]
    assert "bukan diagnosis" in indonesian["warnings"][0].lower()
    assert "not a diagnosis" in english["warnings"][0].lower()


def test_legacy_service_envelope_is_preserved():
    envelope = screen_health(BASE).to_dict("en")
    assert envelope["result"]["bmi"] > 0
    assert envelope["result"]["symptomRisk"] == "low"
    assert envelope["warnings"]


def test_red_flag_symptom_forces_emergency_risk():
    result = screen_health({"symptoms": ["slurred_speech"]}, locale="id")
    assert result.symptom_risk == "emergency"
    assert "safety_emergency_red_flag" in result.safety_flag_keys
