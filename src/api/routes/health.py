from fastapi import APIRouter

from ..schemas.health_response import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="fitsense-ml",
        version="1.0.0",
    )
