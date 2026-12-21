import logging
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, Query

from ...config import PREDICTION_LOG
from ..dependencies import require_api_key
from ...ml.inference import ActivityPredictor, load_default_predictor
from ...ml.model_registry import IncompatibleModelError
from ...ml.monitoring import save_prediction_log
from ...services.service import analyze

logger = logging.getLogger(__name__)

router = APIRouter(tags=["intelligence"], dependencies=[Depends(require_api_key)])


@lru_cache(maxsize=1)
def _predictor() -> ActivityPredictor | None:
    """Load the registry once; incompatible artifacts fall back to rules."""
    try:
        return load_default_predictor()
    except IncompatibleModelError as error:
        logger.warning("ML model registry rejected: %s", ", ".join(error.reasons))
        return None


@router.post("/analyze")
def analyze_observation(
    observation: dict[str, Any],
    locale: str = Query(default="en", pattern="^(id|en)$"),
) -> dict[str, Any]:
    """Validate one observation and return the bounded intelligence envelope."""
    result = analyze(observation, locale=locale, predictor=_predictor())
    try:
        save_prediction_log(
            PREDICTION_LOG,
            {
                "generatedAt": result.get("generatedAt"),
                "locale": result.get("locale"),
                "status": result.get("status"),
                "confidence": result.get("confidence"),
                "dataQuality": result.get("dataQuality"),
                "modelVersion": (result.get("models") or {}).get("modelVersion"),
                # Field names only: never the health values themselves.
                "fields": sorted(observation),
            },
        )
    except OSError:
        # Monitoring must never fail the prediction.
        pass
    return result
