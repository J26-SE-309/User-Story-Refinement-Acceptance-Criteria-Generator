"""FastAPI application exposing the three independently fine-tuned SER models."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Response, status

from app.model_service import (
    InvalidModelOutputError,
    ModelInferenceError,
    ModelService,
    ModelUnavailableError,
    get_model_service,
)
from app.schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateAcceptanceCriteriaResponse,
    GenerateContextRequest,
    GenerateContextResponse,
    GenerateUserStoriesRequest,
    GenerateUserStoriesResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)
Result = TypeVar("Result")


def create_app(model_service: ModelService | None = None) -> FastAPI:
    service = model_service or get_model_service()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.load_all()
        yield

    app = FastAPI(
        title="SER AI Model API",
        description="Local inference API for project context, user-story candidates, and acceptance criteria.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/")
    def root() -> dict[str, str]:
        return {"message": "SER AI Model API is running."}

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        result = HealthResponse.model_validate(service.health())
        if result.status != "ok":
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return result

    @app.post("/models/retry", response_model=HealthResponse)
    def retry_models(response: Response) -> HealthResponse:
        result = HealthResponse.model_validate(service.retry_local_models())
        if result.status != "ok":
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return result

    @app.post("/ai/generate-context", response_model=GenerateContextResponse)
    def generate_context(request: GenerateContextRequest) -> GenerateContextResponse:
        return _run(lambda: service.generate_context(request))

    @app.post("/ai/generate-user-stories", response_model=GenerateUserStoriesResponse)
    def generate_user_stories(request: GenerateUserStoriesRequest) -> GenerateUserStoriesResponse:
        return _run(lambda: service.generate_user_stories(request))

    @app.post(
        "/ai/generate-acceptance-criteria",
        response_model=GenerateAcceptanceCriteriaResponse,
    )
    def generate_acceptance_criteria(
        request: GenerateAcceptanceCriteriaRequest,
    ) -> GenerateAcceptanceCriteriaResponse:
        return _run(lambda: service.generate_acceptance_criteria(request))

    return app


def _run(operation: Callable[[], Result]) -> Result:
    try:
        return operation()
    except ModelUnavailableError as exc:
        logger.error("Model unavailable: %s", exc)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "model_unavailable",
                "model_name": getattr(exc, "model_name", None),
                "message": str(exc),
            },
        ) from exc
    except InvalidModelOutputError as exc:
        logger.warning("Model returned invalid structured output: %s", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "invalid_model_output",
                "model_name": exc.model_name,
                "message": str(exc),
            },
        ) from exc
    except ModelInferenceError as exc:
        logger.exception("Model inference failed.")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            detail={"code": "inference_failed", "message": str(exc)},
        ) from exc


app = create_app()
