from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from .config import FEATURES, TARGETS

DERIVED = ["pace_minutes_per_km", "heart_rate_reserve_proxy", "elevation_per_km"]
ALL_FEATURES = FEATURES + DERIVED
CATEGORICAL = ["activity_kind", "sex", "smoking_status"]
NUMERIC = [x for x in ALL_FEATURES if x not in CATEGORICAL]


def pipeline(model):
    transformer = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])
    return Pipeline([("features", transformer), ("model", model)])


def calorie_model():
    return pipeline(GradientBoostingRegressor(
        n_estimators=250, max_depth=3, loss="huber", random_state=42,
    ))


def intensity_model():
    return pipeline(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ))


def screening_model():
    return pipeline(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ))
