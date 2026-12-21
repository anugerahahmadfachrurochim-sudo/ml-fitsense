from typing import Any

from fastapi import APIRouter

from ...config import SUPPORTED_LOCALES
from ...ml.inference import load_default_predictor
from ...ml.model_registry import IncompatibleModelError

router = APIRouter(tags=["models"])


@router.get("/models")
def models() -> dict[str, Any]:
    """Registry metadata and whether the artifacts pass the compatibility gate."""
    try:
        predictor = load_default_predictor()
    except IncompatibleModelError as error:
        return {
            "status": "rejected",
            "reasons": list(error.reasons),
            "modelVersion": None,
            "trainedAt": None,
            "modules": [],
            "locales": list(SUPPORTED_LOCALES),
            "limitations": [],
        }
    metadata = predictor.metadata
    return {
        "status": "ready",
        "reasons": [],
        "modelVersion": metadata.get("modelVersion"),
        "trainedAt": metadata.get("trainedAt"),
        "modules": predictor.available_models(),
        "locales": list(SUPPORTED_LOCALES),
        "limitations": metadata.get("limitations", []),
    }
