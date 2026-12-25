import json

import pytest

from src.config import MODEL_SPECS
from src.ml.inference import ActivityPredictor
from src.ml.model_registry import IncompatibleModelError
from src.ml.models import ALL_FEATURES


class FakeRegressor:
    def predict(self, frame):
        return [42.0]


class FakeClassifier:
    classes_ = ["0", "1"]

    def predict_proba(self, frame):
        return [[0.8, 0.2]]


class FakeThreeClass:
    classes_ = ["low", "moderate", "high"]

    def predict_proba(self, frame):
        return [[0.1, 0.7, 0.2]]


def _predictor(tmp_path):
    (tmp_path / "metadata.json").write_text(
        json.dumps({"features": ALL_FEATURES}), encoding="utf-8"
    )
    predictor = ActivityPredictor(tmp_path)
    predictor.models = {
        "calorie_model": FakeRegressor(),
        "calorie_nn_model": FakeRegressor(),
        "fitness_model": FakeRegressor(),
        "intensity_model": FakeThreeClass(),
        "symptom_risk_model": FakeThreeClass(),
        "cardiovascular_model": FakeClassifier(),
        "metabolic_model": FakeClassifier(),
    }
    assert set(predictor.available_models()) == set(MODEL_SPECS)
    return predictor


def test_prediction_report_uses_every_module(tmp_path):
    result = _predictor(tmp_path).predict(
        {"activity_kind": "running", "height_cm": 172, "body_weight_kg": 70}
    )
    assert set(result["predictions"]) == {
        "calories", "caloriesNeural", "intensity", "fitness",
        "cardiovascularScreening", "metabolicScreening", "symptomRisk",
    }
    assert result["predictions"]["calories"]["value"] == 42.0
    assert result["healthScreening"]["bmi"] > 0


def test_prediction_report_is_bilingual(tmp_path):
    predictor = _predictor(tmp_path)
    indonesian = predictor.predict({"activity_kind": "walking"}, locale="id")
    english = predictor.predict({"activity_kind": "walking"}, locale="en")
    assert indonesian["locale"] == "id"
    assert english["locale"] == "en"
    assert indonesian["disclaimer"] != english["disclaimer"]
    assert indonesian["healthScreening"]["bmiCategoryLabel"] != (
        english["healthScreening"]["bmiCategoryLabel"]
    )
    assert set(english["disclaimers"]) == {"id", "en"}


def test_predictor_rejects_missing_metadata(tmp_path):
    with pytest.raises(IncompatibleModelError) as error:
        ActivityPredictor(tmp_path)
    assert error.value.reasons == ("model_metadata_missing",)


def test_predictor_rejects_incompatible_features(tmp_path):
    (tmp_path / "metadata.json").write_text(
        json.dumps({"features": ["wrong"]}), encoding="utf-8"
    )
    with pytest.raises(IncompatibleModelError) as error:
        ActivityPredictor(tmp_path)
    assert error.value.reasons == ("incompatible_feature_version",)


def test_missing_inputs_are_reported_as_missing(tmp_path):
    result = _predictor(tmp_path).predict(
        {"activity_kind": "gym", "systolic_bp": 120, "diastolic_bp": 80}
    )
    assert "height_cm" in result["evidence"]["missingFields"]
    assert "systolic_bp" in result["evidence"]["suppliedFields"]
