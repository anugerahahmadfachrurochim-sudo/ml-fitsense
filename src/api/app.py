from fastapi import FastAPI

from .routes.analyze import router as analyze_router
from .routes.health import router as health_router
from .routes.models import router as models_router
from .routes.predict import router as predict_router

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
    app.include_router(models_router)
    app.include_router(analyze_router)
    app.include_router(predict_router)
    return app


app = create_app()
