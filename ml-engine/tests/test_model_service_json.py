import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import model_service
from app.config import Settings
from app.model_service import (
    ACCEPTANCE_CRITERIA_BASE_MODEL,
    InvalidModelOutputError,
    ModelInferenceError,
    ModelInspection,
    ModelService,
    ModelSpec,
    ModelUnavailableError,
)
from app.schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateContextRequest,
    GenerateUserStoriesRequest,
    GenerateUserStoriesResponse,
    HealthResponse,
    ModelHealth,
)


def _settings(tmp_path):
    return Settings(
        project_context_model_path=tmp_path / "context",
        project_context_base_model_path=None,
        user_story_model_path=tmp_path / "stories",
        acceptance_criteria_model_path=tmp_path / "criteria",
    )


def _write_full_checkpoint(path, *, model_type="t5", architecture="T5ForConditionalGeneration"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({
            "model_type": model_type,
            "architectures": [architecture],
            "is_encoder_decoder": True,
        }),
        encoding="utf-8",
    )
    (path / "spiece.model").write_bytes(b"tokenizer")
    (path / "model.safetensors").write_bytes(b"weights")


def test_json_parser_accepts_fenced_json():
    payload = ModelService._parse_json_object('```json\n{"generated_context":"Evidence"}\n```')
    assert payload == {"generated_context": "Evidence"}


def test_json_parser_rejects_empty_and_malformed_output():
    with pytest.raises(InvalidModelOutputError, match="empty"):
        ModelService._parse_json_object(" \n ")
    with pytest.raises(InvalidModelOutputError, match="malformed"):
        ModelService._parse_json_object('{"candidates": [}')


def test_project_context_requires_all_five_nonempty_fields():
    output = {
        "user_actor": "Learner",
        "feature_module": "Tutoring",
        "business_goal": "Book a tutor",
        "existing_system_context": "Not specified",
        "additional_constraints": "Confirm booking policy",
    }

    assert ModelService._parse_project_context(json.dumps(output)).user_actor == "Learner"
    with pytest.raises(InvalidModelOutputError, match="required schema"):
        ModelService._parse_project_context(json.dumps({**output, "business_goal": ""}))
    with pytest.raises(InvalidModelOutputError):
        ModelService._parse_project_context("a, b, c")


def test_project_context_generation_returns_structured_fields(tmp_path):
    service = ModelService(_settings(tmp_path))
    fields = {
        "user_actor": "Learner",
        "feature_module": "Tutoring",
        "business_goal": "Find a tutor",
        "existing_system_context": "Not specified",
        "additional_constraints": "Confirm booking rules",
    }
    prompts = []
    service._generate_text = lambda _name, prompt, *_args, **_kwargs: (
        prompts.append(prompt) or json.dumps(fields)
    )

    response = service.generate_project_context(
        GenerateContextRequest(
            requirement_id="REQ-1",
            requirement="A learner can find a tutor.",
            domain="Education",
        )
    )

    assert response.context_fields.user_actor == "Learner"
    assert "Existing System Context: Not specified" in response.generated_context
    assert "Domain: Education" in prompts[0]


def test_user_story_parser_requires_standard_format_and_three_distinct_candidates(tmp_path):
    stories = [
        "As a learner, I want to reserve a tutor, so that I can get help.",
        "As a learner, I want to compare tutors, so that I can choose a tutor.",
        "As a learner, I want to view tutor availability, so that I can plan a session.",
    ]
    service = ModelService(_settings(tmp_path))
    service._generate_text = lambda *_args, **_kwargs: json.dumps({"user_story": stories.pop(0)})
    response = service.generate_user_stories(
        GenerateUserStoriesRequest(
            requirement_id="REQ-1",
            requirement="A learner can reserve a tutor.",
            confirmed_context="Tutor availability is shown.",
        )
    )
    assert len(response.candidates) == 3

    with pytest.raises(InvalidModelOutputError, match="standard"):
        ModelService._parse_user_story("A learner books a tutor.", 1)

    duplicate_candidates = [
        {"candidate_number": 1, "user_story": "As a learner, I want to book a tutor, so that I can learn.", "focus": "one"},
        {"candidate_number": 2, "user_story": "As a learner, I want to book a tutor, so that I can learn.", "focus": "two"},
        {"candidate_number": 3, "user_story": "As a learner, I want to compare tutors, so that I can choose.", "focus": "three"},
    ]
    with pytest.raises(ValidationError, match="distinct"):
        GenerateUserStoriesResponse.model_validate({
            "requirement_id": "REQ-1",
            "candidates": duplicate_candidates,
            "status": "completed",
        })


def test_acceptance_criteria_requires_all_categories_and_story_relevance():
    categories = ModelService._parse_acceptance_criteria(json.dumps({
        "acceptance_criteria": [
            {
                "category": category,
                "given": "A learner has a tutor slot.",
                "when": "The learner reviews the tutor slot.",
                "then": "The tutor slot is shown.",
            }
            for category in (
                "happy_path",
                "negative",
                "edge_case",
                "security_concurrency_error",
                "failure_exception_handling",
            )
        ]
    }))
    ModelService._validate_criteria_relevance(
        categories,
        "As a learner, I want to review a tutor slot, so that I can book a tutor.",
    )
    assert [item["criteria_id"] for item in categories] == [f"AC{i}" for i in range(1, 6)]
    with pytest.raises(InvalidModelOutputError, match="missing categories"):
        ModelService._parse_acceptance_criteria('{"acceptance_criteria":[]}')
    with pytest.raises(InvalidModelOutputError, match="no identifiable overlap"):
        ModelService._validate_criteria_relevance(
            [{**categories[0], "criteria_id": "AC1"}],
            "As a manager, I want to archive invoices, so that I can close accounts.",
        )


def test_acceptance_criteria_generation_uses_selected_story_and_validates_result(tmp_path):
    service = ModelService(_settings(tmp_path))
    service.settings.acceptance_criteria_path.mkdir(parents=True)
    (service.settings.acceptance_criteria_path / "adapter_model.safetensors").write_bytes(b"test-adapter")
    expected = [
        {
            "category": category,
            "given": "A learner can view a tutor slot.",
            "when": "The learner selects the tutor slot.",
            "then": "The selected tutor slot is displayed.",
        }
        for category in (
            "happy_path",
            "negative",
            "edge_case",
            "security_concurrency_error",
            "failure_exception_handling",
        )
    ]
    prompts = []
    service._generate_text = lambda _name, prompt, *_args, **_kwargs: (
        prompts.append(prompt) or json.dumps({"acceptance_criteria": expected})
    )
    response = service.generate_acceptance_criteria(
        GenerateAcceptanceCriteriaRequest(
            requirement_id="REQ-1",
            candidate_id="REQ-1-S1",
            requirement="A learner can book a tutor slot.",
            confirmed_context="Tutor slots are displayed.",
            selected_user_story="As a learner, I want to view a tutor slot, so that I can book a tutor.",
        )
    )
    assert len(response.acceptance_criteria) == 5
    assert response.model_version.startswith("sha256:")
    assert "TASK: GENERATE_ACCEPTANCE_CRITERIA" in prompts[0]
    assert "As a learner, I want to view a tutor slot" in prompts[0]


def test_acceptance_criteria_parser_accepts_five_category_objects_with_multiple_criteria():
    payload = {
        "acceptance_criteria": [
            {
                "category": category,
                "criteria": [
                    {
                        "given": f"A member can submit a {index} request.",
                        "when": f"The member submits the {index} request.",
                        "then": f"The system records the {index} request.",
                    },
                    {
                        "given": f"A member can review a {index} request.",
                        "when": f"The member opens the {index} request.",
                        "then": f"The request details are shown for {index}.",
                    },
                ],
            }
            for index, category in enumerate(
                (
                    "Happy Path / Success",
                    "Negative / Rejection",
                    "Edge / Boundary Case",
                    "Concurrency / Security / Error",
                    "Failure / Exception Handling",
                ),
                start=1,
            )
        ],
        "validation_warnings": [],
    }

    criteria = ModelService._parse_acceptance_criteria(json.dumps(payload))

    assert len(criteria) == 10
    assert {criterion["category"] for criterion in criteria} == {
        "happy_path",
        "negative",
        "edge_case",
        "security_concurrency_error",
        "failure_exception_handling",
    }


def test_acceptance_criteria_parser_rejects_empty_given_when_then_without_fabricating():
    with pytest.raises(InvalidModelOutputError, match="non-empty given"):
        ModelService._parse_acceptance_criteria(json.dumps({
            "acceptance_criteria": [
                {
                    "category": category,
                    "given": "",
                    "when": "A member submits a request.",
                    "then": "The system checks the request.",
                }
                for category in (
                    "happy_path",
                    "negative",
                    "edge_case",
                    "security_concurrency_error",
                    "failure_exception_handling",
                )
            ]
        }))


def test_acceptance_qwen_adapter_requires_the_named_local_qwen_base(tmp_path):
    settings = _settings(tmp_path)
    adapter = settings.acceptance_criteria_path
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "Qwen/Qwen2.5-3B-Instruct",
        "task_type": "CAUSAL_LM",
        "peft_type": "LORA",
    }), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    base = tmp_path / "qwen-base"
    _write_full_checkpoint(
        base,
        model_type="qwen2",
        architecture="Qwen2ForCausalLM",
    )
    base_config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    base_config["is_encoder_decoder"] = False
    (base / "config.json").write_text(json.dumps(base_config), encoding="utf-8")
    settings.acceptance_criteria_base_model_path = base
    service = ModelService(settings)
    spec = next(spec for spec in service._model_specs() if spec.key == "acceptance_criteria")

    inspection = service._inspect_checkpoint(spec)
    health = service.health()["models"]["acceptance-criteria-qwen"]

    assert inspection.model_source == str(base)
    assert health["adapter_directory"] == str(adapter)
    assert health["adapter_available"] is True
    assert health["base_checkpoint_available"] is True
    assert health["checkpoint_available"] is True
    assert health["ready"] is False


def test_acceptance_qwen_adapter_rejects_another_base_model(tmp_path):
    settings = _settings(tmp_path)
    adapter = settings.acceptance_criteria_path
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "google/flan-t5-base",
        "task_type": "SEQ_2_SEQ_LM",
        "peft_type": "LORA",
    }), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    service = ModelService(settings)
    spec = next(spec for spec in service._model_specs() if spec.key == "acceptance_criteria")

    with pytest.raises(ModelUnavailableError, match="must use Qwen/Qwen2.5-3B-Instruct"):
        service._inspect_checkpoint(spec)


def test_acceptance_model_is_not_ready_when_smoke_inference_fails(tmp_path, monkeypatch):
    service = ModelService(_settings(tmp_path))
    spec = next(spec for spec in service._model_specs() if spec.key == "acceptance_criteria")
    monkeypatch.setattr(service, "_model_specs", lambda: (spec,))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        service,
        "_inspect_checkpoint",
        lambda _spec: ModelInspection(
            "local-qwen",
            "Qwen2ForCausalLM",
            ACCEPTANCE_CRITERIA_BASE_MODEL,
            "local-qwen",
        ),
    )
    monkeypatch.setattr(service, "_load_one", lambda *_args: object())
    monkeypatch.setattr(
        service,
        "_smoke_test_acceptance_criteria",
        lambda: (_ for _ in ()).throw(ModelInferenceError("Smoke inference failed.")),
    )

    status = service.retry_local_models()

    criteria_status = status["models"]["acceptance-criteria-qwen"]
    assert criteria_status["ready"] is False
    assert criteria_status["loaded"] is False
    assert criteria_status["error"] == "Smoke inference failed."


def test_model_discovery_accepts_complete_local_checkpoint(tmp_path):
    path = tmp_path / "stories"
    _write_full_checkpoint(path)
    service = ModelService(_settings(tmp_path))
    inspection = service._inspect_checkpoint(
        ModelSpec("user_stories", "flan_t5_user_story_model", path)
    )
    assert inspection.architecture == "T5ForConditionalGeneration"
    assert inspection.model_source == str(path)


def test_missing_adapter_base_reports_clear_local_only_diagnostic(tmp_path, monkeypatch):
    adapter = tmp_path / "context"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({
            "base_model_name_or_path": "Qwen/Qwen2.5-3B-Instruct",
            "task_type": "CAUSAL_LM",
        }),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    calls = []

    def no_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        raise OSError("not in local cache")

    monkeypatch.setattr(model_service, "snapshot_download", no_download)
    service = ModelService(_settings(tmp_path))
    with pytest.raises(ModelUnavailableError, match="Checkpoint downloads are disabled"):
        service._inspect_checkpoint(
            ModelSpec("project_context", "project_context_model", adapter)
        )
    assert calls == [("Qwen/Qwen2.5-3B-Instruct", {"local_files_only": True})]


def test_retry_checks_adapter_base_locally_without_downloads(tmp_path, monkeypatch):
    adapter = tmp_path / "context"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({
            "base_model_name_or_path": "Qwen/Qwen2.5-3B-Instruct",
            "task_type": "CAUSAL_LM",
        }),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    calls = []

    def no_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        raise OSError("not in local cache")

    monkeypatch.setattr(model_service, "snapshot_download", no_download)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    status = ModelService(_settings(tmp_path)).retry_local_models()

    assert status["models"]["project_context_model"]["ready"] is False
    assert "Checkpoint downloads are disabled" in status["models"]["project_context_model"]["error"]
    assert calls == [("Qwen/Qwen2.5-3B-Instruct", {"local_files_only": True})]


def test_local_loader_passes_local_only_to_transformers(tmp_path, monkeypatch):
    checkpoint = tmp_path / "stories"
    _write_full_checkpoint(checkpoint)
    load_calls = []

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    class FakeModel:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            load_calls.append((source, kwargs))
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

    def fake_config_load(_source, **kwargs):
        load_calls.append(("config", kwargs))
        return SimpleNamespace(is_encoder_decoder=True)

    fake_transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=fake_config_load),
        AutoModelForCausalLM=FakeModel,
        AutoModelForSeq2SeqLM=FakeModel,
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda _source, **kwargs: (
                load_calls.append(("tokenizer", kwargs)) or FakeTokenizer()
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(float16="float16", float32="float32"),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=object))

    loaded = ModelService(_settings(tmp_path))._load_one(
        ModelSpec("user_stories", "flan_t5_user_story_model", checkpoint),
        ModelInspection(str(checkpoint), "T5ForConditionalGeneration"),
    )

    assert loaded.architecture == "seq2seq"
    assert all(call[1]["local_files_only"] is True for call in load_calls)


def test_adapter_loading_uses_local_base_and_local_peft_weights(tmp_path, monkeypatch):
    adapter = tmp_path / "context"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    base = tmp_path / "qwen-base"
    _write_full_checkpoint(
        base,
        model_type="qwen2",
        architecture="Qwen2ForCausalLM",
    )
    load_calls = []

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    class FakeModel:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            load_calls.append(("model", source, kwargs))
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, base_model, adapter_path, **kwargs):
            load_calls.append(("peft", adapter_path, kwargs))
            return base_model

    fake_transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda _source, **kwargs: (
                load_calls.append(("config", _source, kwargs))
                or SimpleNamespace(is_encoder_decoder=False)
            )
        ),
        AutoModelForCausalLM=FakeModel,
        AutoModelForSeq2SeqLM=FakeModel,
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda _source, **kwargs: (
                load_calls.append(("tokenizer", _source, kwargs)) or FakeTokenizer()
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(float16="float16", float32="float32"),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=FakePeftModel))

    loaded = ModelService(_settings(tmp_path))._load_one(
        ModelSpec("project_context", "project_context_model", adapter),
        ModelInspection(str(base), "Qwen2ForCausalLM"),
    )

    assert loaded.architecture == "causal"
    assert all(call[2]["local_files_only"] is True for call in load_calls if call[0] != "tokenizer")
    assert next(call for call in load_calls if call[0] == "peft")[2]["local_files_only"] is True


def test_independent_readiness_and_retry_do_not_block_other_models(tmp_path, monkeypatch):
    service = ModelService(_settings(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    attempts = []

    def inspect(spec):
        attempts.append(spec.key)
        if spec.key != "user_stories":
            raise ModelUnavailableError(f"{spec.model_name} checkpoint missing.")
        return ModelInspection(str(spec.path), "T5ForConditionalGeneration")

    monkeypatch.setattr(service, "_inspect_checkpoint", inspect)
    monkeypatch.setattr(service, "_load_one", lambda *_args: object())
    monkeypatch.setattr(service, "_smoke_test_acceptance_criteria", lambda: None)

    first_status = service.retry_local_models()
    assert first_status["models"]["flan_t5_user_story_model"]["ready"] is True
    assert first_status["models"]["project_context_model"]["ready"] is False
    assert first_status["models"]["acceptance-criteria-qwen"]["ready"] is False
    assert attempts == ["project_context", "user_stories", "acceptance_criteria"]

    second_status = service.retry_local_models()
    assert second_status["models"]["flan_t5_user_story_model"]["ready"] is True
    assert attempts == [
        "project_context",
        "user_stories",
        "acceptance_criteria",
        "project_context",
        "acceptance_criteria",
    ]


def test_health_contract_exposes_each_model_path_and_readiness():
    response = HealthResponse(
        status="degraded",
        device="cpu",
        models={
            "project_context_model": ModelHealth(
                model_name="project_context_model",
                model_path="models/project_context_model",
                loaded=False,
                error="Base checkpoint missing.",
            )
        },
    )
    model_data = response.model_dump()["models"]["project_context_model"]
    assert model_data["model_path"] == "models/project_context_model"
    assert model_data["ready"] is False
    assert "model_path" in response.model_dump_json()
