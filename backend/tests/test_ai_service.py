from types import SimpleNamespace
from uuid import UUID

import pytest

from app.ai_schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateContextRequest,
    GenerateUserStoriesRequest,
    PreviousCandidate,
)
from app.services import ai_service
from app.services.ai_service import AIEngineUnavailableError, AIModelOutputError

REQ = UUID("00000000-0000-0000-0000-000000000011")
PROJECT = UUID("00000000-0000-0000-0000-000000000001")
SESSION = UUID("00000000-0000-0000-0000-000000000021")
CONTEXT = UUID("00000000-0000-0000-0000-000000000031")
CANDIDATE = UUID("00000000-0000-0000-0000-000000000041")


class StubResponse:
    def __init__(self, body, status_code=200):
        self.body = body
        self.status_code = status_code
        self.is_success = 200 <= status_code < 300
        self.text = str(body)

    def json(self):
        return self.body


class StubClient:
    payload = None
    response_body = {}
    response_status = 200

    def __init__(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def post(self, url, json):
        self.url = url
        type(self).payload = json
        type(self).url = url
        return StubResponse(type(self).response_body, type(self).response_status)

    def get(self, url):
        type(self).url = url
        return StubResponse(type(self).response_body, type(self).response_status)


@pytest.fixture(autouse=True)
def stub_http_client(monkeypatch):
    StubClient.payload = None
    StubClient.response_body = {}
    StubClient.response_status = 200
    monkeypatch.setattr(ai_service.httpx, "Client", StubClient)
    monkeypatch.setattr(
        ai_service,
        "get_settings",
        lambda: SimpleNamespace(ai_engine_url="http://localhost:8005", ai_engine_timeout_seconds=180),
    )


def test_context_request_forwards_only_model_contract_fields():
    StubClient.response_body = {
        "requirement_id": str(REQ),
        "generated_context": "Confirmed booking rules.",
        "status": "completed",
    }

    response = ai_service.generate_context(
        GenerateContextRequest(
            requirement_id=REQ,
            project_id=PROJECT,
            requirement="A learner can book a tutor.",
        )
    )

    assert response.generated_context == "Confirmed booking rules."
    assert StubClient.url.endswith("/ai/generate-context")
    assert set(StubClient.payload) == {
        "requirement_id",
        "project_id",
        "requirement",
        "project_documents",
    }


def test_story_request_excludes_backend_only_session_and_context_ids():
    StubClient.response_body = {
        "requirement_id": str(REQ),
        "candidates": [
            {
                "candidate_number": 1,
                "user_story": "As a learner, I want to book a tutor.",
                "focus": "booking",
                "unsupported_assumptions": [],
            },
            {
                "candidate_number": 2,
                "user_story": "As a learner, I want to reserve a tutor.",
                "focus": "reservation",
                "unsupported_assumptions": [],
            },
            {
                "candidate_number": 3,
                "user_story": "As a learner, I want to schedule a tutor.",
                "focus": "scheduling",
                "unsupported_assumptions": [],
            },
        ],
        "status": "completed",
    }
    request = GenerateUserStoriesRequest(
        requirement_id=REQ,
        project_id=PROJECT,
        session_id=SESSION,
        context_id=CONTEXT,
        requirement="A learner can book a tutor.",
        confirmed_context="Tutoring slots are exclusive.",
        previous_candidates=[
            PreviousCandidate(
                candidate_number=1,
                user_story="As a learner, I want to book a tutor.",
                focus="booking",
            )
        ],
    )

    response = ai_service.generate_user_stories(request)

    assert len(response.candidates) == 3
    assert StubClient.url.endswith("/ai/generate-user-stories")
    assert "session_id" not in StubClient.payload
    assert "context_id" not in StubClient.payload
    assert StubClient.payload["previous_candidates"][0]["candidate_number"] == 1


def test_acceptance_request_preserves_selected_story_and_excludes_internal_ids():
    StubClient.response_body = {
        "requirement_id": str(REQ),
        "candidate_id": str(CANDIDATE),
        "model_version": "sha256:test-adapter",
        "acceptance_criteria": [
            {
                "criteria_id": "AC1",
                "category": "happy_path",
                "given": "A tutor has an open slot.",
                "when": "The learner books it.",
                "then": "The slot is reserved.",
                "unsupported_assumptions": [],
            }
        ],
        "status": "completed",
    }
    selected_story = "As a learner, I want to reserve an available tutor slot."

    response = ai_service.generate_acceptance_criteria(
        GenerateAcceptanceCriteriaRequest(
            requirement_id=REQ,
            project_id=PROJECT,
            session_id=SESSION,
            context_id=CONTEXT,
            candidate_id=CANDIDATE,
            requirement="A learner can book a tutor.",
            confirmed_context="Tutoring slots are exclusive.",
            selected_user_story=selected_story,
        )
    )

    assert response.acceptance_criteria[0].criteria_id == "AC1"
    assert StubClient.url.endswith("/ai/generate-acceptance-criteria")
    assert StubClient.payload["selected_user_story"] == selected_story
    assert "session_id" not in StubClient.payload
    assert "context_id" not in StubClient.payload


def test_invalid_model_response_is_rejected():
    StubClient.response_body = {"requirement_id": str(REQ), "candidates": [], "status": "completed"}
    request = GenerateUserStoriesRequest(
        requirement_id=REQ,
        project_id=PROJECT,
        session_id=SESSION,
        context_id=CONTEXT,
        requirement="A learner can book a tutor.",
        confirmed_context="Tutoring slots are exclusive.",
    )

    with pytest.raises(AIModelOutputError):
        ai_service.generate_user_stories(request)


def test_model_inference_failure_remains_distinct_from_invalid_json():
    StubClient.response_status = 502
    StubClient.response_body = {"detail": "Model inference failed."}

    with pytest.raises(ai_service.AIEngineError, match="Model inference failed"):
        ai_service.generate_context(
            GenerateContextRequest(
                requirement_id=REQ,
                project_id=PROJECT,
                requirement="A learner can book a tutor.",
            )
        )


def test_model_status_reports_each_loaded_model():
    StubClient.response_body = {
        "status": "degraded",
        "models": {
            "project_context": {"loaded": True},
            "user_stories": {"loaded": False},
            "acceptance_criteria": {"loaded": True},
        },
    }
    StubClient.response_status = 503

    result = ai_service.get_model_status()

    assert result.status == "degraded"
    assert result.models.model_dump() == {
        "project_context": True,
        "user_stories": False,
        "acceptance_criteria": True,
    }
    assert result.message and "not ready" in result.message
    assert StubClient.url == "http://localhost:8005/health"


def test_model_status_preserves_detailed_local_model_diagnostics():
    StubClient.response_body = {
        "status": "degraded",
        "models": {
            "project_context_model": {
                "model_name": "project_context_model",
                "model_path": "D:/models/project_context_model",
                "architecture": "Qwen2ForCausalLM",
                "checkpoint_available": False,
                "loading": False,
                "loaded": False,
                "ready": False,
                "error": "Qwen base checkpoint is not cached.",
            },
            "flan_t5_user_story_model": {
                "model_name": "flan_t5_user_story_model",
                "model_path": "D:/models/flan_t5_user_story_model",
                "architecture": "T5ForConditionalGeneration",
                "checkpoint_available": True,
                "loading": False,
                "loaded": True,
                "ready": True,
                "device": "cpu",
            },
            "acceptance-criteria-qwen": {
                "model_name": "acceptance-criteria-qwen",
                "model_path": "D:/models/acceptance-criteria-qwen",
                "adapter_directory": "D:/models/acceptance-criteria-qwen",
                "base_model": "Qwen/Qwen2.5-3B-Instruct",
                "base_model_path": "D:/models/Qwen2.5-3B-Instruct",
                "architecture": "Qwen2ForCausalLM",
                "adapter_available": True,
                "base_checkpoint_available": True,
                "checkpoint_available": False,
                "loading": False,
                "loaded": False,
                "ready": False,
                "error": "FLAN-T5 base checkpoint is not cached.",
            },
        },
    }
    StubClient.response_status = 503

    result = ai_service.get_model_status()

    assert result.models.project_context is False
    assert result.models.user_stories is True
    story_detail = result.model_details["flan_t5_user_story_model"]
    assert story_detail.architecture == "T5ForConditionalGeneration"
    assert story_detail.model_path == "D:/models/flan_t5_user_story_model"
    assert result.model_details["project_context_model"].error == "Qwen base checkpoint is not cached."


def test_retry_requests_local_model_loading_endpoint():
    StubClient.response_body = {
        "status": "degraded",
        "models": {
            "project_context_model": {"loaded": False, "error": "Base missing"},
            "flan_t5_user_story_model": {"loaded": True},
            "acceptance-criteria-qwen": {"loaded": False, "error": "Base missing"},
        },
    }
    StubClient.response_status = 503

    result = ai_service.retry_model_loading()

    assert result.status == "degraded"
    assert StubClient.url == "http://localhost:8005/models/retry"
    assert StubClient.payload == {}


def test_model_status_is_ready_only_when_all_models_are_loaded():
    StubClient.response_body = {
        "status": "ok",
        "models": {name: {"loaded": True} for name in ai_service.MODEL_NAMES},
    }

    result = ai_service.get_model_status()

    assert result.status == "ready"
    assert result.message is None
    assert all(result.models.model_dump().values())


def test_model_status_explains_when_service_cannot_be_reached(monkeypatch):
    def fail_health_check(self, url):
        raise ai_service.httpx.ConnectError("connection refused")

    monkeypatch.setattr(StubClient, "get", fail_health_check)

    result = ai_service.get_model_status()

    assert result.status == "unreachable"
    assert result.models.model_dump() == {
        "project_context": False,
        "user_stories": False,
        "acceptance_criteria": False,
    }
    assert "http://localhost:8005" in (result.message or "")


def test_generation_connection_error_names_the_configured_service(monkeypatch):
    def fail_generation(self, url, json):
        raise ai_service.httpx.ConnectError("connection refused")

    monkeypatch.setattr(StubClient, "post", fail_generation)

    with pytest.raises(AIEngineUnavailableError) as error:
        ai_service.generate_context(
            GenerateContextRequest(
                requirement_id=REQ,
                project_id=PROJECT,
                requirement="A learner can book a tutor.",
            )
        )

    assert "http://localhost:8005" in str(error.value)


def test_ai_workflow_api_exposes_model_status(client, monkeypatch):
    status = ai_service.AIEngineStatusResponse(
        status="unreachable",
        models=ai_service.AIModelAvailability(
            project_context=False,
            user_stories=False,
            acceptance_criteria=False,
        ),
        message="The AI model service could not be reached.",
    )
    monkeypatch.setattr("app.api.v1.ai_workflow.get_model_status", lambda: status)

    response = client.get("/api/v1/ai/model-status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "unreachable",
        "models": {
            "project_context": False,
            "user_stories": False,
            "acceptance_criteria": False,
        },
        "model_details": {},
        "message": "The AI model service could not be reached.",
    }


def test_ai_workflow_api_exposes_local_model_retry(client, monkeypatch):
    status = ai_service.AIEngineStatusResponse(
        status="degraded",
        models=ai_service.AIModelAvailability(
            project_context=False,
            user_stories=True,
            acceptance_criteria=False,
        ),
        model_details={
            "flan_t5_user_story_model": ai_service.AIModelReadiness(
                model_name="flan_t5_user_story_model",
                ready=True,
                loaded=True,
                checkpoint_available=True,
            )
        },
        message="Two model checkpoints are unavailable.",
    )
    monkeypatch.setattr("app.api.v1.ai_workflow.retry_model_loading", lambda: status)

    response = client.post("/api/v1/ai/model-status/retry")

    assert response.status_code == 200
    assert response.json()["models"]["user_stories"] is True
    assert response.json()["model_details"]["flan_t5_user_story_model"]["ready"] is True
