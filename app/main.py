"""FastAPI application factory, lifespan, routers, and exception handlers."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api import auth, cleaning, ckd, data, diabetes, eda, export, ml_lab, pages, pneumonia, preprocessing, viz
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.security import AuthenticationRedirectException, hash_password
from app.services.model_registry import ModelRegistry
from app.services.pneumonia_service import PneumoniaService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize logging, hash admin password, and initialize model registry once at startup."""
    settings = get_settings()
    setup_logging(settings.APP_ENV)
    app.state.admin_password_hash = hash_password(settings.ADMIN_PASSWORD)
    registry = ModelRegistry()
    registry.initialize()
    app.state.model_registry = registry
    app.state.pneumonia_service = PneumoniaService()
    logger.info("Application startup complete (env=%s)", settings.APP_ENV)
    yield
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Medical Data Lab & Disease Prediction",
        version="0.1.0",
        lifespan=lifespan,
    )

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.exception_handler(AuthenticationRedirectException)
    async def auth_redirect_handler(request: Request, exc: AuthenticationRedirectException):
        """Redirect unauthenticated HTML page requests to /login."""
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """Return a clean JSON error instead of exposing a stack trace."""
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    app.include_router(auth.router)
    app.include_router(pages.router)
    app.include_router(data.router)
    app.include_router(cleaning.router)
    app.include_router(eda.router)
    app.include_router(viz.router)
    app.include_router(preprocessing.router)
    app.include_router(ml_lab.router)
    app.include_router(export.router)
    app.include_router(ckd.router)
    app.include_router(diabetes.router)
    app.include_router(pneumonia.router)

    return app


app = create_app()
