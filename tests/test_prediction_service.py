from src.services.prediction_service import predict_activity


class FakeModel:
    def predict(self, observation, locale="id"):
        return {
            "modelVersion": "test-v1",
            "predictions": {"intensity": {"status": "ok", "label": "moderate"}},
            "recommendations": [{"key": "rec", "text": "Keep going."}],
            "disclaimers": {"id": "id-text", "en": "en-text"},
        }


def test_prediction_service_has_shared_result_metadata_without_model():
    result = predict_activity(
        {
            "activity_kind": "walking",
            "average_heart_rate": 90,
            "source": "manual",
            "observed_at": "2026-12-11T10:00:00+00:00",
        }
    )

    assert result["status"] == "ok"
    assert result["ruleVersion"] == "fitness-rules-v1"
    assert "dataQuality" in result
    assert result["modelVersion"] is None
    assert result["baseline"]["activityKind"] == "walking"


def test_prediction_service_merges_the_model_report():
    result = predict_activity({"activity_kind": "walking"}, FakeModel(), locale="en")

    assert result["status"] == "ok"
    assert result["modelVersion"] == "test-v1"
    assert result["predictions"]["intensity"]["label"] == "moderate"
    assert result["recommendations"][0]["text"] == "Keep going."
    assert set(result["disclaimers"]) == {"id", "en"}
