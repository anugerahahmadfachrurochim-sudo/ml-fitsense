from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ..notifications.discord import notify_startup
from .routes.analyze import router as analyze_router
from .routes.health import router as health_router
from .routes.models import router as models_router
from .routes.predict import router as predict_router
from .routes.motion import router as motion_router

API_VERSION = "1.0.0"
SERVICE_PORT = 8082


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    notify_startup(port=SERVICE_PORT, version=API_VERSION)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="FitSense ML Intelligence API",
        version=API_VERSION,
        description=(
            "Educational fitness and health screening. Not a diagnosis and not "
            "a medical device."
        ),
        lifespan=_lifespan,
    )
    app.include_router(health_router)
    app.include_router(models_router)
    app.include_router(analyze_router)
    app.include_router(predict_router)
    app.include_router(motion_router)
    return app


app = create_app()
