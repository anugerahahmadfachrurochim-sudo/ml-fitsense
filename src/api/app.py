from fastapi import FastAPI

from .routes.analyze import router as analyze_router
from .routes.health import router as health_router

API_VERSION = "1.0.0"


def create_app() -> FastAPI:
    app = FastAPI(
        title="FitSense ML Intelligence API",
        version=API_VERSION,
        description=(
            "Educational fitness and health screening. Not a diagnosis and not "
            "a medical device."
        ),
    )
    app.include_router(health_router)
    app.include_router(analyze_router)
    return app


app = create_app()
