from src.services.prediction_service import predict_activity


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
    assert result["rule_version"] == "fitness-rules-v1"
    assert "data_quality" in result
    assert result["model_version"] is None
