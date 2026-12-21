from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ...ml.inference import load_default_predictor
from ...ml.model_registry import IncompatibleModelError

router = APIRouter(tags=["prediction"])


@router.post("/predict")
def predict_activity(
    activity: dict[str, Any],
    locale: str = Query(default="en", pattern="^(id|en)$"),
) -> dict[str, Any]:
    """Run every trained module on one activity observation.

    Unlike `/analyze`, which always answers with the rules-based envelope,
    this endpoint requires a compatible model registry.
    """
    try:
        predictor = load_default_predictor()
    except IncompatibleModelError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "model_registry_rejected",
                "reasons": list(error.reasons),
            },
        ) from error
    return predictor.predict(activity, locale=locale)
