"""Training helpers that prevent subject leakage in motion experiments."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def grouped_subject_split(
    frame: pd.DataFrame,
    *,
    subject_column: str = "subject_id",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows while keeping every subject in exactly one partition."""
    if subject_column not in frame.columns:
        raise ValueError(f"missing subject column: {subject_column}")
    if frame.empty:
        raise ValueError("motion dataset must not be empty")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_indices, test_indices = next(
        splitter.split(frame, groups=frame[subject_column])
    )
    return frame.iloc[train_indices].copy(), frame.iloc[test_indices].copy()
