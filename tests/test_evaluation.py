from src.ml.evaluation import (
    evaluate_predictions,
    expected_calibration_error,
    release_gate,
)


def rows(profile: str, count: int, *, correct: bool, confidence: float, abstained: bool = False) -> list[dict]:
    return [
        {
            "profile": profile,
            "correct": correct,
            "confidence": confidence,
            "abstained": abstained,
        }
        for _ in range(count)
    ]


def test_calibration_error_is_zero_when_perfectly_calibrated():
    assert expected_calibration_error([0.0, 1.0], [False, True]) == 0.0


def test_calibration_error_grows_for_overconfidence():
    error = expected_calibration_error([0.95] * 10, [False] * 10)
    assert error > 0.8


def test_evaluation_groups_profiles_and_reports_abstention():
    data = (
        rows("general", 40, correct=True, confidence=0.9)
        + rows("general", 10, correct=False, confidence=0.5, abstained=True)
        + rows("athlete", 5, correct=True, confidence=0.8)
    )
    report = evaluate_predictions(data)
    assert report["samples"] == 55
    assert report["abstention_rate"] == round(10 / 55, 4)
    cells = {cell["profile"]: cell for cell in report["cells"]}
    assert cells["general"]["released"] is True
    assert cells["athlete"]["released"] is False


def test_release_gate_blocks_missing_unstable_and_miscalibrated_profiles():
    data = (
        rows("general", 40, correct=True, confidence=0.9)
        + rows("athlete", 5, correct=True, confidence=0.9)
        + rows("older_adult", 40, correct=False, confidence=0.99)
    )
    report = evaluate_predictions(data)
    problems = release_gate(report)
    assert "missing_profile_chronic_condition" in problems
    assert "unstable_cell_athlete" in problems
    assert "calibration_above_limit_older_adult" in problems


def test_release_gate_passes_for_stable_calibrated_profiles():
    data = (
        rows("general", 40, correct=True, confidence=1.0)
        + rows("athlete", 40, correct=True, confidence=1.0)
        + rows("older_adult", 40, correct=True, confidence=1.0)
        + rows("chronic_condition", 40, correct=True, confidence=1.0)
    )
    assert release_gate(evaluate_predictions(data)) == ()
