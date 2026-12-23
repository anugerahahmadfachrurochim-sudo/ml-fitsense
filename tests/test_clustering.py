import pandas as pd
import pytest

from src.config import FEATURE_DEFAULTS
from src.data.features import build_features
from src.ml.clustering import (
    ALL_FEATURES,
    NUMERIC,
    choose_k,
    fit_segments,
    kmeans_pipeline,
    load_segments,
    save_segments,
)


def _frame(rows_per_group: int = 12) -> pd.DataFrame:
    groups = [
        {
            "activity_kind": "walking",
            "body_weight_kg": 95.0,
            "height_cm": 160.0,
            "age_years": 55.0,
            "systolic_bp": 150.0,
            "diastolic_bp": 95.0,
            "sleep_hours": 5.0,
            "fatigue": 1,
            "symptom_count": 3,
        },
        {
            "activity_kind": "running",
            "body_weight_kg": 60.0,
            "height_cm": 175.0,
            "age_years": 28.0,
            "systolic_bp": 115.0,
            "diastolic_bp": 72.0,
            "sleep_hours": 8.0,
            "fatigue": 0,
            "symptom_count": 0,
        },
        {
            "activity_kind": "cycling",
            "body_weight_kg": 75.0,
            "height_cm": 168.0,
            "age_years": 40.0,
            "systolic_bp": 130.0,
            "diastolic_bp": 82.0,
            "sleep_hours": 7.0,
            "fatigue": 0,
            "symptom_count": 1,
        },
    ]
    rows = []
    for group in groups:
        for index in range(rows_per_group):
            row = dict(FEATURE_DEFAULTS)
            row.update(group)
            row["duration_minutes"] = 20.0 + index
            row["calories"] = 100.0 + index * 5 + group["age_years"]
            rows.append(row)
    return build_features(pd.DataFrame(rows))


def test_fit_segments_groups_every_row():
    frame = _frame()
    result = fit_segments(frame, clusters=3)

    assert len(result.labels) == len(frame)
    assert set(result.labels) == {0, 1, 2}
    assert result.metrics["rows"] == len(frame)
    assert result.metrics["clusters"] == 3
    assert isinstance(result.metrics["silhouette"], float)
    assert sum(item["size"] for item in result.profiles) == len(frame)
    assert {item["cluster"] for item in result.profiles} == {0, 1, 2}
    # Shares are rounded per segment, so allow the rounding remainder.
    assert abs(sum(item["share"] for item in result.profiles) - 1.0) < 1e-3
    for segment in result.profiles:
        assert set(segment["numericMeans"]) == set(NUMERIC)
        assert "activity_kind" in segment["categories"]


def test_profiles_report_targets_as_context_only():
    result = fit_segments(_frame(), clusters=3)
    assert all("calories" in segment["context"] for segment in result.profiles)


def test_choose_k_scores_each_candidate():
    chosen = choose_k(_frame(), k_range=range(2, 5))

    assert 2 <= chosen["bestK"] <= 4
    assert chosen["scores"]
    for score in chosen["scores"].values():
        assert score["silhouette"] <= 1
        assert score["inertia"] >= 0


def test_pipeline_assigns_new_rows():
    frame = _frame()
    model = kmeans_pipeline(3).fit(frame[ALL_FEATURES])

    labels = model.predict(frame.head(5)[ALL_FEATURES])
    assert len(labels) == 5


def test_segments_roundtrip(tmp_path):
    frame = _frame()
    result = fit_segments(frame, clusters=3)

    path = save_segments(result, tmp_path / "segments.joblib")
    loaded = load_segments(path)

    assert loaded["metrics"] == result.metrics
    assert loaded["profiles"] == result.profiles
    assert list(loaded["model"].predict(frame[ALL_FEATURES])) == list(
        result.labels
    )


def test_fit_segments_rejects_empty_data():
    with pytest.raises(ValueError):
        fit_segments(pd.DataFrame())


def test_fit_segments_rejects_too_many_clusters():
    with pytest.raises(ValueError):
        fit_segments(_frame(rows_per_group=1), clusters=5)
