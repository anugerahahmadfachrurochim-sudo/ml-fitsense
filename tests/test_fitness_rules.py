from src.domain.fitness_rules import classify_activity


def test_supported_activity_returns_explainable_intensity():
    result = classify_activity(
        {
            "activity_kind": "running",
            "average_heart_rate": 145,
            "source": "wearable",
            "observed_at": "2026-12-11T10:00:00+00:00",
        }
    )

    assert result.activity_kind == "running"
    assert result.intensity == "vigorous"
    assert result.status == "ok"
    assert result.explanation_keys


def test_unknown_activity_abstains():
    result = classify_activity({"activity_kind": "unknown-sport"})

    assert result.status == "insufficient_data"
    assert result.activity_kind == "unknown"
