from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ...data.motion_features import build_motion_features
from ...domain.motion_schema import parse_motion_window
from ...ml.motion_classifier import classify_motion
from ..dependencies import require_api_key

router = APIRouter(tags=["motion"], dependencies=[Depends(require_api_key)])


@router.post("/motion/predict")
def predict_motion(window: dict[str, Any]) -> dict[str, Any]:
    """Classify a motion window for backend fallback inference."""
    try:
        parsed = parse_motion_window(window)
        features = build_motion_features(parsed.samples)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "windowId": parsed.window_id,
        **classify_motion(features),
    }
