import pytest

from src.data.motion_features import build_motion_features


def test_motion_features_capture_axis_statistics_and_magnitude():
    samples = [
        {
            "accelerometer_x": 1.0,
            "accelerometer_y": 0.0,
            "accelerometer_z": 0.0,
            "gyroscope_x": 0.1,
            "gyroscope_y": 0.2,
            "gyroscope_z": 0.3,
        },
        {
            "accelerometer_x": 3.0,
            "accelerometer_y": 0.0,
            "accelerometer_z": 0.0,
            "gyroscope_x": 0.3,
            "gyroscope_y": 0.2,
            "gyroscope_z": 0.1,
        },
    ]

    features = build_motion_features(samples)

    assert features["accelerometer_x_mean"] == pytest.approx(2.0)
    assert features["accelerometer_x_std"] == pytest.approx(1.0)
    assert features["accelerometer_magnitude_mean"] == pytest.approx(2.0)
    assert features["gyroscope_magnitude_max"] == pytest.approx(
        (0.3**2 + 0.2**2 + 0.1**2) ** 0.5
    )


def test_motion_features_reject_empty_or_incomplete_windows():
    with pytest.raises(ValueError, match="at least one sample"):
        build_motion_features([])

    with pytest.raises(ValueError, match="missing"):
        build_motion_features([{"accelerometer_x": 1.0}])
