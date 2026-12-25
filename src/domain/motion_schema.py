"""Validation for raw smartphone motion windows."""

from dataclasses import dataclass
from math import isfinite
from typing import Any


MOTION_FIELDS = (
    "accelerometer_x",
    "accelerometer_y",
    "accelerometer_z",
    "gyroscope_x",
    "gyroscope_y",
    "gyroscope_z",
)


@dataclass(frozen=True)
class MotionWindow:
    window_id: str
    samples: tuple[dict[str, float], ...]


def parse_motion_window(payload: dict[str, Any]) -> MotionWindow:
    window_id = payload.get("window_id")
    if not isinstance(window_id, str) or not window_id.strip():
        raise ValueError("window_id is required")

    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("motion window requires at least one sample")

    samples: list[dict[str, float]] = []
    for index, raw_sample in enumerate(raw_samples):
        if not isinstance(raw_sample, dict):
            raise ValueError(f"sample {index} must be an object")
        missing = [field for field in MOTION_FIELDS if field not in raw_sample]
        if missing:
            raise ValueError(f"sample {index} is missing: {', '.join(missing)}")
        sample: dict[str, float] = {}
        for field in MOTION_FIELDS:
            value = raw_sample[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"sample {index} field {field} must be numeric")
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError(f"sample {index} field {field} must be finite")
            sample[field] = numeric
        samples.append(sample)

    return MotionWindow(window_id=window_id.strip(), samples=tuple(samples))
