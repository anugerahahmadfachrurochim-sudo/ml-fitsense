import pandas as pd

from src.ml.motion_training import grouped_subject_split


def test_motion_training_keeps_subjects_out_of_other_splits():
    frame = pd.DataFrame(
        {
            "subject_id": ["a", "a", "b", "b", "c", "c"],
            "activity": ["walking", "running"] * 3,
        }
    )

    train, test = grouped_subject_split(frame, test_size=1 / 3)

    assert set(train["subject_id"]).isdisjoint(test["subject_id"])
    assert len(train) + len(test) == len(frame)
