"""Model factories for every FitSense prediction module."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ..config import FEATURES
from ..data.features import DERIVED_FEATURES

ALL_FEATURES = FEATURES + DERIVED_FEATURES
CATEGORICAL = ["activity_kind", "sex", "smoking_status"]
NUMERIC = [column for column in ALL_FEATURES if column not in CATEGORICAL]


def pipeline(model) -> Pipeline:
    transformer = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numeric", "passthrough", NUMERIC),
        ]
    )
    return Pipeline([("features", transformer), ("model", model)])


def calorie_model() -> Pipeline:
    return pipeline(
        GradientBoostingRegressor(
            n_estimators=250, max_depth=3, loss="huber", random_state=42
        )
    )


def fitness_model() -> Pipeline:
    return pipeline(
        GradientBoostingRegressor(
            n_estimators=250, max_depth=3, loss="huber", random_state=42
        )
    )


def intensity_model() -> Pipeline:
    return pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    )


def screening_model() -> Pipeline:
    return pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    )
