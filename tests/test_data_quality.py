from datetime import datetime, timezone, timedelta

from src.data.data_quality import assess_observation_quality


def test_complete_recent_observation_is_high_quality():
    report = assess_observation_quality(
        {
            "source": "wearable",
            "observed_at": "2026-12-11T10:00:00+00:00",
            "heart_rate": 72,
        },
        now=datetime(2026, 12, 11, 11, tzinfo=timezone.utc),
    )

    assert report.quality == "high"
    assert report.stale is False


def test_stale_observation_is_marked_stale():
    report = assess_observation_quality(
        {
            "source": "manual",
            "observed_at": (datetime.now(timezone.utc) - timedelta(days=60)).isoformat(),
            "weight_kg": 70,
        }
    )

    assert report.stale is True
    assert "stale" in report.reasons
