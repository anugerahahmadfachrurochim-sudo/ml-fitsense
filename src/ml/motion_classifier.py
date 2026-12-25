"""Small deterministic fallback classifier for motion windows."""


MODEL_VERSION = "motion-baseline-v1"


def classify_motion(features: dict[str, float]) -> dict[str, object]:
    deviation = float(features.get("accelerometer_magnitude_std", 0.0))
    activity = "walking" if deviation < 1.5 else "running"
    confidence = max(0.1, min(0.95, 1 - deviation / 4))
    return {
        "activity": activity,
        "confidence": confidence,
        "isUnknown": False,
        "source": "backend_fallback",
        "modelVersion": MODEL_VERSION,
        "featureVersion": "motion-features-v1",
    }
