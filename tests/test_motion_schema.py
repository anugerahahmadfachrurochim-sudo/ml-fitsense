import pytest

from src.domain.motion_schema import parse_motion_window


def test_motion_window_parser_returns_canonical_samples():
    result = parse_motion_window(
        {
            "window_id": "window-1",
            "samples": [
                {
                    "accelerometer_x": 1,
                    "accelerometer_y": 2,
                    "accelerometer_z": 3,
                    "gyroscope_x": 0.1,
                    "gyroscope_y": 0.2,
                    "gyroscope_z": 0.3,
                }
            ],
        }
    )

    assert result.window_id == "window-1"
    assert result.samples[0]["accelerometer_z"] == 3.0


def test_motion_window_parser_rejects_empty_and_incomplete_payloads():
    with pytest.raises(ValueError, match="window_id"):
        parse_motion_window({"samples": []})

    with pytest.raises(ValueError, match="at least one"):
        parse_motion_window({"window_id": "window-1", "samples": []})
