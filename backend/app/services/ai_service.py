"""HTTP client for the independent local SER model-serving API."""

from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.ai_schemas import (
    AIEngineStatusResponse,
    AIModelAvailability,
    AIModelReadiness,
    GenerateAcceptanceCriteriaRequest,
    GenerateContextRequest,
    GenerateUserStoriesRequest,
    ModelAcceptanceCriteriaResponse,
    ModelContextResponse,
    ModelUserStoriesResponse,
)
from app.config import get_settings

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
MODEL_NAMES = ("project_context", "user_stories", "acceptance_criteria")
MODEL_DETAIL_NAMES = {
    "project_context": "project_context_model",
    "user_stories": "flan_t5_user_story_model",
    "acceptance_criteria": "acceptance-criteria-qwen",
}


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
        raise AIEngineUnavailableError(
            f"The AI model service at {settings.ai_engine_url} could not be reached. "
            "Check that it is running and that AI_ENGINE_URL is reachable from the story-refinement API."
        ) from exc

    try:
        error_payload = response.json()
    except ValueError:
        error_payload = None
    error_detail = error_payload.get("detail") if isinstance(error_payload, dict) else None
    if isinstance(error_detail, dict):
        error_message = error_detail.get("message")
    elif isinstance(error_detail, str):
        error_message = error_detail
    else:
        error_message = None

    if response.status_code == 502 and error_payload and isinstance(error_detail, dict):
        if error_detail.get("code") == "inference_failed":
            raise AIEngineError(error_message or "Model inference failed.")
        if error_detail.get("code") == "invalid_model_output":
            raise AIModelOutputError(error_message or "The model output failed validation.")
    if response.status_code == 502 and "model inference failed" in response.text.lower():
        raise AIEngineError(error_message or "Model inference failed.")
    if response.status_code == 502:
        raise AIModelOutputError(
            error_message or "The model returned output that failed structured validation."
        )
    if response.status_code == 503:
        raise AIEngineUnavailableError(
            error_message or "One or more configured AI models are unavailable."
        )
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


def _request_model_status(retry_local_models: bool = False) -> AIEngineStatusResponse:
    """Read model readiness or request a strictly local-only loading retry."""
    settings = get_settings()
    url = f"{settings.ai_engine_url.rstrip('/')}/models/retry" if retry_local_models else (
        f"{settings.ai_engine_url.rstrip('/')}/health"
    )
    unavailable_models = AIModelAvailability(
        project_context=False,
        user_stories=False,
        acceptance_criteria=False,
    )
    unavailable_details = {
        model_name: AIModelReadiness(
            model_name=model_name,
            error="The AI model service could not be reached.",
        )
        for model_name in MODEL_DETAIL_NAMES.values()
    }
    try:
        timeout = (
            settings.ai_engine_timeout_seconds
            if retry_local_models
            else min(settings.ai_engine_timeout_seconds, 5.0)
        )
        with httpx.Client(timeout=timeout) as client:
            if retry_local_models:
                response = client.post(url, json={})
            else:
                response = client.get(url)
    except httpx.TimeoutException:
        return AIEngineStatusResponse(
            status="unreachable",
            models=unavailable_models,
            model_details=unavailable_details,
            message=f"The AI model service at {settings.ai_engine_url} did not respond to its health check.",
        )
    except httpx.HTTPError:
        return AIEngineStatusResponse(
            status="unreachable",
            models=unavailable_models,
            model_details=unavailable_details,
            message=(
                f"The AI model service at {settings.ai_engine_url} could not be reached. "
                "Start the model API and ensure AI_ENGINE_URL is reachable from the story-refinement API."
            ),
        )

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if not isinstance(payload, dict) or not isinstance(payload.get("models"), dict):
        return AIEngineStatusResponse(
            status="unreachable",
            models=unavailable_models,
            model_details=unavailable_details,
            message=f"The AI model service at {settings.ai_engine_url} returned an invalid health response.",
        )

    model_details: dict[str, AIModelReadiness] = {}
    model_states: dict[str, bool] = {}
    for internal_name in MODEL_NAMES:
        detail_name = MODEL_DETAIL_NAMES[internal_name]
        raw_status = payload["models"].get(detail_name, payload["models"].get(internal_name))
        if isinstance(raw_status, dict):
            readiness = AIModelReadiness.model_validate(
                {
                    "model_name": raw_status.get("model_name", detail_name),
                    "model_path": raw_status.get("model_path", ""),
                    "adapter_directory": raw_status.get("adapter_directory", ""),
                    "base_model": raw_status.get("base_model"),
                    "base_model_path": raw_status.get("base_model_path"),
                    "architecture": raw_status.get("architecture"),
                    "adapter_available": raw_status.get("adapter_available", False),
                    "base_checkpoint_available": raw_status.get("base_checkpoint_available", False),
                    "checkpoint_available": raw_status.get("checkpoint_available", False),
                    "loading": raw_status.get("loading", False),
                    "loaded": raw_status.get("loaded", False),
                    "ready": raw_status.get("ready", raw_status.get("loaded", False)),
                    "device": raw_status.get("device"),
                    "error": raw_status.get("error"),
                }
            )
        else:
            is_ready = raw_status is True
            readiness = AIModelReadiness(
                model_name=detail_name,
                loaded=is_ready,
                ready=is_ready,
                checkpoint_available=is_ready,
            )
        model_details[detail_name] = readiness
        model_states[internal_name] = readiness.ready

    models = AIModelAvailability(**model_states)
    if response.is_success and payload.get("status") == "ok" and all(model_states.values()):
        return AIEngineStatusResponse(
            status="ready",
            models=models,
            model_details=model_details,
        )

    unavailable = [
        f"{detail.model_name}: {detail.error}"
        for detail in model_details.values()
        if not detail.ready
    ]
    return AIEngineStatusResponse(
        status="degraded",
        models=models,
        model_details=model_details,
        message=(
            "The AI model service is running, but one or more generation models are not ready."
            + (f" {'; '.join(unavailable)}" if unavailable else "")
        ),
    )


def get_model_status() -> AIEngineStatusResponse:
    """Report readiness without causing model loading or checkpoint downloads."""
    return _request_model_status()


def retry_model_loading() -> AIEngineStatusResponse:
    """Request a local-only model loading retry; never initiate checkpoint downloads."""
    return _request_model_status(retry_local_models=True)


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
        "domain": request.domain,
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
