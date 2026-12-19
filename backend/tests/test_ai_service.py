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
from app.services.ai_service import AIModelOutputError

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
