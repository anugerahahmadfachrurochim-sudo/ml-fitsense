from typing import Any

from fastapi import APIRouter, Query

from ...service import analyze

router = APIRouter(tags=["intelligence"])


@router.post("/analyze")
def analyze_observation(
    observation: dict[str, Any],
    locale: str = Query(default="en", pattern="^(id|en)$"),
) -> dict[str, Any]:
    """Validate one observation and return the bounded intelligence envelope."""
    return analyze(observation, locale=locale)
