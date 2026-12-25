from src.ml.motion_classifier import classify_motion


def test_motion_classifier_returns_a_versioned_prediction():
    result = classify_motion(
        {
            "accelerometer_magnitude_std": 0.2,
            "gyroscope_magnitude_mean": 0.3,
        }
    )

    assert result["activity"] == "walking"
    assert result["modelVersion"] == "motion-baseline-v1"
    assert result["source"] == "backend_fallback"
