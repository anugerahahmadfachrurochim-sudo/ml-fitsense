from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from ..dependencies import require_api_key
from ...notifications.discord import notify_model_rejected
from ...ml.inference import load_default_predictor
from ...ml.model_registry import IncompatibleModelError
from ...services.prediction_service import predict_activity as build_prediction

router = APIRouter(tags=["prediction"], dependencies=[Depends(require_api_key)])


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
        notify_model_rejected(error.reasons)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "model_registry_rejected",
                "reasons": list(error.reasons),
            },
        ) from error
    return build_prediction(activity, predictor, locale=locale)
