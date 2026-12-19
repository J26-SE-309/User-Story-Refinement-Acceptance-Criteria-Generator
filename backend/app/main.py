"""FastAPI application for the User Story Refinement and Acceptance Criteria Generator."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__, db
from app.api import health
from app.api.v1 import ai_workflow, requirements, routes
from app.config import get_settings
from app.services.story_model import ModelUnavailableError, load_model

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if db.database_ok():
            message = "Database connection established."
            logger.info(message)
        else:
            message = "Database connection unavailable."
            logger.warning(message)
        print(f"[startup] {message}", flush=True)
        try:
            load_model()
        except ModelUnavailableError as exc:
            logger.warning("Fine-tuned story model unavailable; database APIs remain available: %s", exc)
        yield

    app = FastAPI(
        title="User Story Refinement and Acceptance Criteria Generator API",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_settings().cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(requirements.router, prefix="/api/v1")
    app.include_router(requirements.project_requirements_router, prefix="/api/v1")
    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(ai_workflow.router, prefix="/api/v1")
    return app


app = create_app()
