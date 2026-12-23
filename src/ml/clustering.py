"""K-Means segmentation over every FitSense activity and health feature.

The segmenter reuses the feature engineering and column registry of the
supervised models, so a segment describes a whole row: activity metrics, body
measurements, cardiovascular and metabolic signals, symptoms, and lifestyle
inputs. Clustering is descriptive only. A cluster number carries no meaning
until its profile is read back, and it is never a diagnosis.

Targets (calories, intensity, fitness score, screening labels) do not shape
the clusters. When they are present in the frame they are reported per segment
as context, which keeps the grouping free of label leakage.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models import ALL_FEATURES, CATEGORICAL, NUMERIC

DEFAULT_K_RANGE = range(2, 9)
DEFAULT_SAMPLE_SIZE = 3000
RANDOM_STATE = 42


@dataclass(frozen=True)
class SegmentResult:
    """A fitted segmenter plus the report that explains it."""

    model: Pipeline
    labels: np.ndarray
    metrics: dict
    profiles: list[dict]

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Assign feature-engineered rows to their nearest segment."""
        return self.model.predict(data[ALL_FEATURES])

    def to_dict(self) -> dict:
        return {"metrics": self.metrics, "segments": self.profiles}


def _preprocessor() -> ColumnTransformer:
    """Scale numerics and one-hot encode categories for Euclidean distances."""
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            ("numeric", StandardScaler(), NUMERIC),
        ]
    )


def kmeans_pipeline(clusters: int, seed: int = RANDOM_STATE) -> Pipeline:
    if clusters < 2:
        raise ValueError("clusters must be at least 2")
    return Pipeline(
        [
            ("features", _preprocessor()),
            (
                "model",
                KMeans(n_clusters=clusters, n_init=10, random_state=seed),
            ),
        ]
    )


def _sample(frame: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame
    return frame.sample(n=sample_size, random_state=seed)


def _silhouette(model: Pipeline, frame: pd.DataFrame) -> float | None:
    """Silhouette on the transformed space, capped to a sample for speed."""
    labels = model.predict(frame)
    if len(set(labels)) < 2 or len(frame) <= len(set(labels)):
        return None
    transformed = model.named_steps["features"].transform(frame)
    return round(float(silhouette_score(transformed, labels)), 4)


def choose_k(
    data: pd.DataFrame,
    k_range=DEFAULT_K_RANGE,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_STATE,
) -> dict:
    """Score each candidate k by silhouette and return the best one."""
    frame = data[ALL_FEATURES].drop_duplicates()
    if len(frame) < 3:
        raise ValueError("need at least 3 distinct rows to choose k")

    sample = _sample(frame, sample_size, seed)
    max_k = min(max(k_range), len(sample) - 1)
    scores: dict[int, dict] = {}
    for clusters in [value for value in k_range if 2 <= value <= max_k]:
        model = kmeans_pipeline(clusters, seed)
        labels = model.fit_predict(sample)
        if len(set(labels)) < 2:
            continue
        transformed = model.named_steps["features"].transform(sample)
        scores[clusters] = {
            "silhouette": round(
                float(silhouette_score(transformed, labels)), 4
            ),
            "inertia": round(float(model.named_steps["model"].inertia_), 2),
        }

    if not scores:
        raise ValueError("no k produced at least two clusters")
    best = max(scores, key=lambda value: scores[value]["silhouette"])
    return {
        "bestK": int(best),
        "scores": {str(value): score for value, score in scores.items()},
    }


def _context_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column not in ALL_FEATURES and column != "_cluster"
    ]


def _profile_summary(
    rows: pd.DataFrame, total: int, context: list[str]
) -> dict:
    numeric = rows[NUMERIC].mean(numeric_only=True)
    summary = {
        "size": int(len(rows)),
        "share": round(len(rows) / total, 4),
        "numericMeans": {
            name: round(float(value), 3) for name, value in numeric.items()
        },
        "categories": {
            name: [
                {"value": str(value), "share": round(float(share), 4)}
                for value, share in rows[name]
                .value_counts(normalize=True)
                .head(3)
                .items()
            ]
            for name in CATEGORICAL
        },
    }
    if context:
        summary["context"] = {
            column: (
                round(float(rows[column].mean()), 3)
                if pd.api.types.is_numeric_dtype(rows[column])
                else (
                    str(rows[column].mode().iloc[0])
                    if not rows[column].mode().empty
                    else None
                )
            )
            for column in context
        }
    return summary


def fit_segments(
    data: pd.DataFrame,
    clusters: int | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_STATE,
) -> SegmentResult:
    """Group every row into `clusters` segments (chosen by silhouette if None).

    `data` must already be feature-engineered with
    `src.data.features.build_features`; extra columns such as targets are kept
    for the per-segment context report only.
    """
    if data.empty:
        raise ValueError("cannot segment an empty dataset")
    frame = data[ALL_FEATURES]
    distinct = len(frame.drop_duplicates())
    if distinct < 3:
        raise ValueError("need at least 3 distinct rows to segment")

    if clusters is None:
        selection = choose_k(data, sample_size=sample_size, seed=seed)
        clusters = selection["bestK"]
    else:
        selection = {}
    if clusters < 2:
        raise ValueError("clusters must be at least 2")
    if clusters > distinct:
        raise ValueError("clusters must not exceed distinct rows")

    model = kmeans_pipeline(clusters, seed)
    labels = model.fit_predict(frame)
    silhouette = _silhouette(model, _sample(frame, sample_size, seed))

    metrics = {
        "rows": int(len(frame)),
        "features": len(ALL_FEATURES),
        "clusters": int(clusters),
        "silhouette": silhouette,
        "inertia": round(float(model.named_steps["model"].inertia_), 2),
        "selection": selection,
    }

    profiled = data.copy()
    profiled["_cluster"] = labels
    context = _context_columns(data)
    profiles = [
        {
            "cluster": int(index),
            **_profile_summary(rows, len(profiled), context),
        }
        for index, rows in profiled.groupby("_cluster")
    ]
    profiles.sort(key=lambda item: item["cluster"])
    return SegmentResult(
        model=model, labels=labels, metrics=metrics, profiles=profiles
    )


def save_segments(result: SegmentResult, path: Path) -> Path:
    """Persist the fitted pipeline together with its report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": result.model,
            "metrics": result.metrics,
            "profiles": result.profiles,
        },
        path,
    )
    return path


def load_segments(path: Path) -> dict:
    """Load a saved segment artifact: model, metrics, and profiles."""
    return joblib.load(Path(path))
