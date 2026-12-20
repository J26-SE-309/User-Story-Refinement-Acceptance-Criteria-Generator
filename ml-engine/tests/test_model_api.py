from fastapi.testclient import TestClient

from app.main import create_app
from app.model_service import InvalidModelOutputError


class StubModelService:
    def __init__(self):
        self.retry_calls = 0

    def load_all(self):
        return None

    def health(self):
        return {
            "status": "degraded",
            "device": "cpu",
            "models": {
                "project_context_model": {
                    "model_name": "project_context_model",
                    "model_path": "D:/models/project_context_model",
                    "architecture": "Qwen2ForCausalLM",
                    "checkpoint_available": False,
                    "loading": False,
                    "loaded": False,
                    "ready": False,
                    "device": "cpu",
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
                    "error": None,
                },
                "acceptance-criteria-qwen": {
                    "model_name": "acceptance-criteria-qwen",
                    "model_path": "D:/models/acceptance-criteria-qwen",
                    "architecture": "T5ForConditionalGeneration",
                    "checkpoint_available": False,
                    "loading": False,
                    "loaded": False,
                    "ready": False,
                    "device": "cpu",
                    "error": "FLAN-T5 base checkpoint is not cached.",
                },
            },
        }

    def retry_local_models(self):
        self.retry_calls += 1
        return self.health()


def test_health_reports_independent_local_model_diagnostics():
    service = StubModelService()
    with TestClient(create_app(service)) as client:
        response = client.get("/health")

    assert response.status_code == 503
    result = response.json()
    assert result["models"]["flan_t5_user_story_model"]["ready"] is True
    assert result["models"]["project_context_model"]["ready"] is False
    assert result["models"]["project_context_model"]["model_path"] == "D:/models/project_context_model"


def test_retry_endpoint_only_calls_local_loading_retry():
    service = StubModelService()
    with TestClient(create_app(service)) as client:
        response = client.post("/models/retry")

    assert response.status_code == 503
    assert service.retry_calls == 1
    assert response.json()["models"]["flan_t5_user_story_model"]["ready"] is True


def test_invalid_generation_output_returns_a_structured_error():
    class InvalidOutputService(StubModelService):
        def generate_context(self, _request):
            raise InvalidModelOutputError(
                "Project context is missing business_goal.",
                "project_context_model",
            )

    with TestClient(create_app(InvalidOutputService())) as client:
        response = client.post(
            "/ai/generate-context",
            json={
                "requirement_id": "REQ-1",
                "requirement": "A learner can book a tutor.",
            },
        )

    assert response.status_code == 502
    assert response.json()["detail"] == {
        "code": "invalid_model_output",
        "model_name": "project_context_model",
        "message": "Project context is missing business_goal.",
    }
