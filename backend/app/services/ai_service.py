"""HTTP client for the independent local SER model-serving API."""

from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.ai_schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateContextRequest,
    GenerateUserStoriesRequest,
    ModelAcceptanceCriteriaResponse,
    ModelContextResponse,
    ModelUserStoriesResponse,
)
from app.config import get_settings

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class AIEngineError(RuntimeError):
    """Base error for communication with the model API."""


class AIEngineUnavailableError(AIEngineError):
    """The model service is unavailable or reports a missing model."""


class AIEngineTimeoutError(AIEngineError):
    """Model inference exceeded the configured HTTP timeout."""


class AIModelOutputError(AIEngineError):
    """The model service returned malformed or invalid structured output."""


def _post(path: str, payload: dict, response_model: type[ResponseModel]) -> ResponseModel:
    settings = get_settings()
    url = f"{settings.ai_engine_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=settings.ai_engine_timeout_seconds) as client:
            response = client.post(url, json=payload)
    except httpx.TimeoutException as exc:
        raise AIEngineTimeoutError("The AI model service timed out.") from exc
    except httpx.HTTPError as exc:
        raise AIEngineUnavailableError("The AI model service could not be reached.") from exc

    if response.status_code == 502 and "model inference failed" in response.text.lower():
        raise AIEngineError("Model inference failed.")
    if response.status_code == 502:
        raise AIModelOutputError("The model returned output that failed structured validation.")
    if response.status_code == 503:
        raise AIEngineUnavailableError("One or more configured AI models are unavailable.")
    if response.status_code in {400, 422}:
        raise AIModelOutputError("The AI model API rejected the request contract.")
    if not response.is_success:
        raise AIEngineUnavailableError(
            f"The AI model service returned HTTP {response.status_code}."
        )

    try:
        return response_model.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise AIModelOutputError("The AI model service returned an invalid response contract.") from exc


def generate_context(request: GenerateContextRequest) -> ModelContextResponse:
    payload = request.model_dump(
        mode="json",
        include={"requirement_id", "requirement", "project_documents", "project_id"},
    )
    return _post("/ai/generate-context", payload, ModelContextResponse)


def generate_user_stories(request: GenerateUserStoriesRequest) -> ModelUserStoriesResponse:
    payload = {
        "requirement_id": str(request.requirement_id),
        "project_id": str(request.project_id),
        "requirement": request.requirement,
        "confirmed_context": request.confirmed_context,
        "previous_candidates": [
            candidate.model_dump() for candidate in request.previous_candidates or []
        ],
    }
    response = _post("/ai/generate-user-stories", payload, ModelUserStoriesResponse)
    if response.requirement_id != str(request.requirement_id):
        raise AIModelOutputError("User-story model returned a different requirement ID.")
    return response


def generate_acceptance_criteria(
    request: GenerateAcceptanceCriteriaRequest,
) -> ModelAcceptanceCriteriaResponse:
    payload = {
        "requirement_id": str(request.requirement_id),
        "candidate_id": str(request.candidate_id),
        "project_id": str(request.project_id),
        "requirement": request.requirement,
        "confirmed_context": request.confirmed_context,
        "selected_user_story": request.selected_user_story,
    }
    response = _post(
        "/ai/generate-acceptance-criteria",
        payload,
        ModelAcceptanceCriteriaResponse,
    )
    if (
        response.requirement_id != str(request.requirement_id)
        or response.candidate_id != str(request.candidate_id)
    ):
        raise AIModelOutputError("Acceptance-criteria model returned mismatched request identifiers.")
    return response
