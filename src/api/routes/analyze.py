from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Query

from ...config import MODEL_DIR
from ...inference import ActivityPredictor
from ...service import analyze

router = APIRouter(tags=["intelligence"])


@lru_cache(maxsize=1)
def _predictor() -> ActivityPredictor:
    """Load the trained model registry once, on the first prediction."""
    return ActivityPredictor(MODEL_DIR)


@router.post("/analyze")
def analyze_observation(
    observation: dict[str, Any],
    locale: str = Query(default="en", pattern="^(id|en)$"),
) -> dict[str, Any]:
    """Validate one observation and return the bounded intelligence envelope."""
    return analyze(observation, locale=locale, predictor=_predictor())
