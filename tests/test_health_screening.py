from src.health_screening import screen_health


def test_health_screening_calculates_bmi_and_ideal_weight():
    result = screen_health({
        "height_cm": 170, "body_weight_kg": 70,
        "systolic_bp": 120, "diastolic_bp": 80,
        "resting_heart_rate": 65, "fasting_glucose_mg_dl": 90,
        "hba1c_percent": 5.2, "symptom_risk_level": "low",
    })
    assert 18.5 <= result.bmi < 25
    assert result.ideal_weight_min_kg < result.ideal_weight_max_kg
