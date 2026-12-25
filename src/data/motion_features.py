"""Deterministic feature extraction for smartphone motion windows."""

from math import sqrt
from statistics import mean, pstdev
from typing import Mapping, Sequence


MOTION_AXES = (
    "accelerometer_x",
    "accelerometer_y",
    "accelerometer_z",
    "gyroscope_x",
    "gyroscope_y",
    "gyroscope_z",
)


def _magnitude(samples: Sequence[Mapping[str, float]], prefix: str) -> list[float]:
    axes = tuple(f"{prefix}_{axis}" for axis in ("x", "y", "z"))
    return [
        sqrt(sum(float(sample[axis]) ** 2 for axis in axes))
        for sample in samples
    ]


def build_motion_features(
    samples: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    """Extract stable statistics from one validated motion window."""
    if not samples:
        raise ValueError("motion window requires at least one sample")

    missing = sorted(
        axis for axis in MOTION_AXES if any(axis not in sample for sample in samples)
    )
    if missing:
        raise ValueError(f"motion window is missing fields: {', '.join(missing)}")

    features: dict[str, float] = {}
    for axis in MOTION_AXES:
        values = [float(sample[axis]) for sample in samples]
        features[f"{axis}_mean"] = mean(values)
        features[f"{axis}_std"] = pstdev(values)

    for prefix in ("accelerometer", "gyroscope"):
        magnitudes = _magnitude(samples, prefix)
        features[f"{prefix}_magnitude_mean"] = mean(magnitudes)
        features[f"{prefix}_magnitude_std"] = pstdev(magnitudes)
        features[f"{prefix}_magnitude_max"] = max(magnitudes)

    return features
