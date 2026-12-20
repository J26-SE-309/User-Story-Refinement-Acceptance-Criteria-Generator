"""Load and run the three independent, locally fine-tuned SER models."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateAcceptanceCriteriaResponse,
    GenerateContextRequest,
    GenerateContextResponse,
    GenerateUserStoriesRequest,
    GenerateUserStoriesResponse,
    ModelHealth,
    ProjectContextFields,
    UserStoryCandidate,
)

logger = logging.getLogger(__name__)


class ModelServiceError(RuntimeError):
    """Base error for model loading and inference failures."""


class ModelUnavailableError(ModelServiceError):
    """A model or its required base model is unavailable."""

    def __init__(self, message: str, model_name: str | None = None) -> None:
        super().__init__(message)
        self.model_name = model_name


class ModelInferenceError(ModelServiceError):
    """Model inference failed."""


class InvalidModelOutputError(ModelServiceError):
    """Generated output is empty, malformed, or violates the JSON contract."""

    def __init__(self, message: str, model_name: str | None = None) -> None:
        super().__init__(message)
        self.model_name = model_name


@dataclass
class LoadedModel:
    tokenizer: Any
    model: Any
    architecture: str
    device: str
    lock: threading.Lock


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_name: str
    path: Path
    configured_base_path: Path | None = None


@dataclass(frozen=True)
class ModelInspection:
    model_source: str
    architecture: str
    base_model: str | None = None
    base_model_path: str | None = None


MODEL_PUBLIC_NAMES = {
    "project_context": "project_context_model",
    "user_stories": "flan_t5_user_story_model",
    "acceptance_criteria": "acceptance-criteria-qwen",
}
ACCEPTANCE_CRITERIA_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MODEL_TASK_ARCHITECTURES = {
    "CAUSAL_LM": "causal",
    "SEQ_2_SEQ_LM": "seq2seq",
}
CONTEXT_FIELDS = (
    ("user_actor", "User / Actor"),
    ("feature_module", "Feature / Module"),
    ("business_goal", "Business Goal"),
    ("existing_system_context", "Existing System Context"),
    ("additional_constraints", "Additional Constraints"),
)
CRITERIA_CATEGORIES = (
    "happy_path",
    "negative",
    "edge_case",
    "security_concurrency_error",
    "failure_exception_handling",
)


class ModelService:
    """Holds exactly one loaded instance of each configured fine-tuned model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._models: dict[str, LoadedModel] = {}
        self._health: dict[str, ModelHealth] = {
            spec.key: ModelHealth(
                model_name=spec.model_name,
                model_path=str(spec.path),
                adapter_directory=str(spec.path),
                error="Model loading has not started.",
            )
            for spec in self._model_specs()
        }
        self._load_lock = threading.Lock()
        self._device = "cpu"

    @property
    def device(self) -> str:
        return self._device

    def _model_specs(self) -> tuple[ModelSpec, ...]:
        return (
            ModelSpec(
                key="project_context",
                model_name=MODEL_PUBLIC_NAMES["project_context"],
                path=self.settings.project_context_path,
                configured_base_path=self.settings.project_context_base_path,
            ),
            ModelSpec(
                key="user_stories",
                model_name=MODEL_PUBLIC_NAMES["user_stories"],
                path=self.settings.user_story_path,
            ),
            ModelSpec(
                key="acceptance_criteria",
                model_name=MODEL_PUBLIC_NAMES["acceptance_criteria"],
                path=self.settings.acceptance_criteria_path,
                configured_base_path=self.settings.acceptance_criteria_base_path,
            ),
        )

    def load_all(self) -> None:
        """Load every local model independently; one missing model never blocks the others."""
        with self._load_lock:
            try:
                import torch
            except ImportError as exc:
                for spec in self._model_specs():
                    self._mark_runtime_unavailable(
                        spec,
                        f"PyTorch is unavailable: {exc}",
                    )
                return

            if self.settings.model_device == "cuda" and not torch.cuda.is_available():
                for spec in self._model_specs():
                    self._mark_runtime_unavailable(
                        spec,
                        "MODEL_DEVICE=cuda was requested but this PyTorch installation has no CUDA support.",
                    )
                return
            self._device = (
                "cuda"
                if self.settings.model_device == "cuda"
                or (self.settings.model_device == "auto" and torch.cuda.is_available())
                else "cpu"
            )

            for spec in self._model_specs():
                if spec.key in self._models:
                    continue
                try:
                    inspection = self._inspect_checkpoint(spec)
                    current = self._health[spec.key].model_copy(
                        update={
                            "checkpoint_available": True,
                            "loading": True,
                            "error": None,
                            "base_model": inspection.base_model,
                            "base_model_path": inspection.base_model_path,
                            "architecture": inspection.architecture,
                            "device": self._device,
                        }
                    )
                    self._health[spec.key] = current
                    loaded = self._load_one(spec, inspection)
                    self._models[spec.key] = loaded
                    if spec.key == "acceptance_criteria":
                        self._smoke_test_acceptance_criteria()
                    self._health[spec.key] = current.model_copy(
                        update={
                            "loading": False,
                            "loaded": True,
                            "ready": True,
                            "adapter_available": spec.key == "acceptance_criteria",
                            "base_checkpoint_available": spec.key == "acceptance_criteria",
                            "checkpoint_available": True,
                        }
                    )
                    logger.info(
                        "Loaded %s from %s (%s on %s)",
                        spec.model_name,
                        spec.path,
                        inspection.architecture,
                        self._device,
                    )
                except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    self._models.pop(spec.key, None)
                    if isinstance(exc, ModelUnavailableError):
                        exc.model_name = spec.model_name
                    self._set_model_error(spec, str(exc) or type(exc).__name__)
                    logger.exception("Could not load %s from %s", spec.model_name, spec.path)

    def health(self) -> dict[str, Any]:
        models = {
            spec.model_name: self._health[spec.key].model_dump()
            for spec in self._model_specs()
        }
        return {
            "status": "ok" if all(item["ready"] for item in models.values()) else "degraded",
            "device": self._device,
            "models": models,
        }

    def retry_local_models(self) -> dict[str, Any]:
        """Retry only failed local loads; all Transformers and Hub reads are local-only."""
        self.load_all()
        return self.health()

    def _set_model_error(self, spec: ModelSpec, message: str) -> None:
        current = self._health[spec.key]
        self._health[spec.key] = current.model_copy(
            update={
                "checkpoint_available": current.checkpoint_available,
                "loading": False,
                "loaded": False,
                "ready": False,
                "device": self._device,
                "error": message,
            }
        )

    def _mark_runtime_unavailable(self, spec: ModelSpec, message: str) -> None:
        try:
            inspection = self._inspect_checkpoint(spec)
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self._set_model_error(spec, f"{exc} Runtime loading is also unavailable: {message}")
            return

        current = self._health[spec.key].model_copy(
            update={
                "checkpoint_available": True,
                "base_model": inspection.base_model,
                "base_model_path": inspection.base_model_path,
                "architecture": inspection.architecture,
            }
        )
        self._health[spec.key] = current
        self._set_model_error(spec, message)

    @staticmethod
    def _validate_checkpoint_files(path: Path, label: str) -> None:
        if not path.is_dir():
            raise ModelUnavailableError(f"{label} directory does not exist: {path}")

        config_path = path / "config.json"
        if not config_path.is_file():
            raise ModelUnavailableError(f"{label} is missing config.json: {path}")

        index_files = (
            path / "model.safetensors.index.json",
            path / "pytorch_model.bin.index.json",
        )
        index_path = next((candidate for candidate in index_files if candidate.is_file()), None)
        if index_path:
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                shards = set(index["weight_map"].values())
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ModelUnavailableError(f"{label} has an invalid weight index: {index_path}") from exc
            missing = sorted(shard for shard in shards if not (path / shard).is_file())
            if missing:
                raise ModelUnavailableError(f"{label} is missing weight shard(s): {', '.join(missing)}")
        elif not any(
            (path / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        ):
            raise ModelUnavailableError(f"{label} has no model.safetensors or pytorch_model.bin: {path}")

    @staticmethod
    def _validate_tokenizer_files(path: Path, label: str) -> None:
        tokenizer_files = ("tokenizer.json", "spiece.model", "tokenizer.model", "vocab.json")
        if not any((path / filename).is_file() for filename in tokenizer_files):
            raise ModelUnavailableError(f"{label} is missing its tokenizer files: {path}")

    def _find_base_model(
        self,
        spec: ModelSpec,
        base_model: str,
    ) -> Path:
        if spec.configured_base_path is not None:
            base_path = spec.configured_base_path
            self._validate_checkpoint_files(base_path, f"Configured base model '{base_model}'")
            return base_path

        cache_kwargs = self._cache_kwargs()
        try:
            cached_path = Path(
                snapshot_download(
                    repo_id=base_model,
                    local_files_only=True,
                    **cache_kwargs,
                )
            )
        except (OSError, ValueError) as exc:
            base_setting = (
                "PROJECT_CONTEXT_BASE_MODEL_PATH"
                if spec.key == "project_context"
                else "ACCEPTANCE_CRITERIA_BASE_MODEL_PATH"
            )
            raise ModelUnavailableError(
                f"Adapter at {spec.path} requires the local base checkpoint '{base_model}', "
                f"but it is not cached. Set {base_setting} to a complete local checkpoint. "
                "Checkpoint downloads are disabled."
            ) from exc
        self._validate_checkpoint_files(cached_path, f"Cached base model '{base_model}'")
        return cached_path

    def _inspect_checkpoint(self, spec: ModelSpec) -> ModelInspection:
        status = self._health[spec.key]
        self._health[spec.key] = status.model_copy(update={"error": None, "loading": False})
        if not spec.path.is_dir():
            raise ModelUnavailableError(f"Model directory does not exist: {spec.path}")

        self._validate_tokenizer_files(spec.path, f"Model '{spec.model_name}'")
        adapter_config_path = spec.path / "adapter_config.json"
        if adapter_config_path.is_file():
            try:
                adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ModelUnavailableError(f"Invalid adapter configuration: {adapter_config_path}") from exc
            base_model = adapter_config.get("base_model_name_or_path")
            task_type = adapter_config.get("task_type")
            if not isinstance(base_model, str) or not base_model.strip():
                raise ModelUnavailableError(f"{adapter_config_path} does not name a base model.")
            if (
                spec.key == "acceptance_criteria"
                and adapter_config.get("peft_type") != "LORA"
            ):
                raise ModelUnavailableError(
                    f"{spec.model_name} must be a PEFT LoRA adapter."
                )
            if not any(
                (spec.path / filename).is_file()
                for filename in ("adapter_model.safetensors", "adapter_model.bin")
            ):
                raise ModelUnavailableError(f"Adapter weights are missing from {spec.path}.")
            self._health[spec.key] = self._health[spec.key].model_copy(
                update={
                    "adapter_available": True,
                    "adapter_directory": str(spec.path),
                    "model_path": str(spec.path),
                }
            )
            if (
                spec.key == "acceptance_criteria"
                and base_model != ACCEPTANCE_CRITERIA_BASE_MODEL
            ):
                raise ModelUnavailableError(
                    f"{spec.model_name} must use {ACCEPTANCE_CRITERIA_BASE_MODEL}; "
                    f"adapter config names {base_model!r}."
                )
            expected_architecture = MODEL_TASK_ARCHITECTURES.get(task_type)
            self._health[spec.key] = self._health[spec.key].model_copy(
                update={
                    "base_model": base_model,
                    "architecture": expected_architecture,
                }
            )
            model_source = self._find_base_model(spec, base_model)
            self._health[spec.key] = self._health[spec.key].model_copy(
                update={
                    "base_checkpoint_available": True,
                    "base_model_path": str(model_source),
                }
            )
            config_path = model_source / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            architecture = (config.get("architectures") or [config.get("model_type")])[0]
            is_encoder_decoder = bool(config.get("is_encoder_decoder", False))
            actual_task = "SEQ_2_SEQ_LM" if is_encoder_decoder else "CAUSAL_LM"
            if task_type and task_type != actual_task:
                raise ModelUnavailableError(
                    f"Adapter task_type={task_type!r} conflicts with its local base architecture "
                    f"({actual_task})."
                )
            self._health[spec.key] = self._health[spec.key].model_copy(
                update={"checkpoint_available": True}
            )
            return ModelInspection(
                model_source=str(model_source),
                architecture=str(architecture),
                base_model=base_model,
                base_model_path=str(model_source),
            )

        if spec.key == "acceptance_criteria":
            raise ModelUnavailableError(
                f"The {spec.model_name} LoRA adapter is not available: "
                f"missing {adapter_config_path}."
            )
        self._validate_checkpoint_files(spec.path, f"Model '{spec.model_name}'")
        self._health[spec.key] = self._health[spec.key].model_copy(
            update={"checkpoint_available": True}
        )
        try:
            config = json.loads((spec.path / "config.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelUnavailableError(f"Invalid model configuration: {spec.path / 'config.json'}") from exc
        architecture = (config.get("architectures") or [config.get("model_type")])[0]
        return ModelInspection(model_source=str(spec.path), architecture=str(architecture))

    def _load_one(self, spec: ModelSpec, inspection: ModelInspection) -> LoadedModel:
        import torch
        from peft import PeftModel
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        config = AutoConfig.from_pretrained(
            inspection.model_source,
            local_files_only=True,
            **self._cache_kwargs(),
        )
        encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))
        architecture = "seq2seq" if encoder_decoder else "causal"
        tokenizer = AutoTokenizer.from_pretrained(
            inspection.model_source if spec.key == "acceptance_criteria" else str(spec.path),
            local_files_only=True,
            **(self._cache_kwargs() if spec.key == "acceptance_criteria" else {}),
        )
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_class = AutoModelForSeq2SeqLM if encoder_decoder else AutoModelForCausalLM
        model_kwargs: dict[str, Any] = {
            "dtype": torch.float16 if self._device == "cuda" else torch.float32,
            "local_files_only": True,
            **self._cache_kwargs(),
        }
        base_model_instance = model_class.from_pretrained(
            inspection.model_source,
            **model_kwargs,
        )
        if (spec.path / "adapter_config.json").is_file():
            model = PeftModel.from_pretrained(
                base_model_instance,
                str(spec.path),
                is_trainable=False,
                local_files_only=True,
            )
        else:
            model = base_model_instance

        model.to(self._device)
        model.eval()
        return LoadedModel(tokenizer, model, architecture, self._device, threading.Lock())

    def _smoke_test_acceptance_criteria(self) -> None:
        request = GenerateAcceptanceCriteriaRequest(
            requirement_id="LOCAL-SMOKE-TEST",
            candidate_id="LOCAL-SMOKE-TEST-CANDIDATE",
            domain="Local inference readiness check",
            requirement="A member can submit a request that is checked for validity.",
            confirmed_context="Only valid requests are accepted; invalid requests are rejected.",
            selected_user_story=(
                "As a member, I want to submit a valid request, so that the system can "
                "accept or reject that request."
            ),
        )
        self.generate_acceptance_criteria(request)

    def _cache_kwargs(self) -> dict[str, str]:
        cache_dir = self.settings.resolved_cache_dir
        return {"cache_dir": str(cache_dir)} if cache_dir else {}

    def _required_model(self, name: str) -> LoadedModel:
        model = self._models.get(name)
        if model is not None:
            return model
        health = self._health.get(name)
        reason = health.error if health and health.error else "Model loading has not completed."
        raise ModelUnavailableError(reason, MODEL_PUBLIC_NAMES[name])

    def _generate_text(
        self,
        model_name: str,
        prompt: str,
        max_new_tokens: int,
        num_beams: int = 1,
    ) -> str:
        import torch

        loaded = self._required_model(model_name)
        tokenizer = loaded.tokenizer
        try:
            if loaded.architecture == "causal" and getattr(tokenizer, "chat_template", None):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self._input_limit(tokenizer),
            )
            inputs = {key: value.to(loaded.device) for key, value in inputs.items()}
            input_length = inputs["input_ids"].shape[-1]
            generation_args: dict[str, Any] = {
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "num_beams": num_beams,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if loaded.architecture == "causal":
                generation_args["repetition_penalty"] = 1.05

            with loaded.lock, torch.inference_mode():
                generated = loaded.model.generate(**generation_args)

            tokens = generated[0]
            if loaded.architecture == "causal":
                tokens = tokens[input_length:]
            result = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            if not result:
                raise InvalidModelOutputError(
                    f"{MODEL_PUBLIC_NAMES[model_name]} returned an empty generation.",
                    MODEL_PUBLIC_NAMES[model_name],
                )
            return result
        except InvalidModelOutputError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise ModelInferenceError(
                f"Inference failed for {MODEL_PUBLIC_NAMES[model_name]}: {exc}"
            ) from exc

    def _input_limit(self, tokenizer: Any) -> int:
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 1_000_000:
            return min(self.settings.max_input_tokens, tokenizer_limit)
        return self.settings.max_input_tokens

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any]:
        text = raw.strip()
        if not text:
            raise InvalidModelOutputError("Model returned an empty response.")
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1).strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            if start < 0:
                raise InvalidModelOutputError("Model response does not contain a JSON object.")
            try:
                payload, _ = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError as exc:
                raise InvalidModelOutputError("Model returned malformed JSON.") from exc
        if not isinstance(payload, dict):
            raise InvalidModelOutputError("Model response must be a JSON object.")
        return payload

    @staticmethod
    def _validate_model_payload(
        model: type[BaseModel],
        payload: dict[str, Any],
        model_name: str,
    ) -> Any:
        try:
            return model.model_validate(payload)
        except (ValidationError, TypeError) as exc:
            raise InvalidModelOutputError(
                f"{model_name} output does not match its required schema: {exc}",
                model_name,
            ) from exc

    @staticmethod
    def _normalise_label(label: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()

    @classmethod
    def _parse_labeled_context(cls, raw: str) -> dict[str, str]:
        aliases = {
            "user actor": "user_actor",
            "actor": "user_actor",
            "user": "user_actor",
            "feature module": "feature_module",
            "feature": "feature_module",
            "module": "feature_module",
            "business goal": "business_goal",
            "goal": "business_goal",
            "existing system context": "existing_system_context",
            "system context": "existing_system_context",
            "additional constraints": "additional_constraints",
            "constraints": "additional_constraints",
        }
        fields: dict[str, list[str]] = {}
        current: str | None = None
        for line in raw.splitlines():
            match = re.match(r"^\s*(?:[-*]\s*)?([^:]+)\s*:\s*(.*)$", line)
            if match:
                key = aliases.get(cls._normalise_label(match.group(1).strip(" -*")))
                if key:
                    current = key
                    fields.setdefault(key, [])
                    if match.group(2).strip():
                        fields[key].append(match.group(2).strip())
                    continue
            if current and line.strip():
                fields[current].append(line.strip())

        return {
            key: "\n".join(values).strip()
            for key, values in fields.items()
            if values
        }

    @classmethod
    def _parse_project_context(cls, raw: str) -> ProjectContextFields:
        model_name = MODEL_PUBLIC_NAMES["project_context"]
        try:
            payload = cls._parse_json_object(raw)
            payload = payload.get("context_fields", payload.get("project_context", payload))
            if not isinstance(payload, dict):
                raise InvalidModelOutputError("Project context must be a JSON object.", model_name)
        except InvalidModelOutputError as exc:
            if "JSON object" not in str(exc) and "malformed JSON" not in str(exc):
                raise InvalidModelOutputError(str(exc), model_name) from exc
            payload = cls._parse_labeled_context(raw)
        return cls._validate_model_payload(ProjectContextFields, payload, model_name)

    @classmethod
    def _parse_user_story(cls, raw: str, candidate_number: int) -> UserStoryCandidate:
        model_name = MODEL_PUBLIC_NAMES["user_stories"]
        text = raw.strip()
        payload: dict[str, Any] = {}
        if text.startswith(("{", "```")):
            try:
                payload = cls._parse_json_object(text)
            except InvalidModelOutputError as exc:
                raise InvalidModelOutputError(str(exc), model_name) from exc
            nested_candidate = payload.get("candidate")
            if isinstance(nested_candidate, dict):
                payload = nested_candidate
        if "user_story" not in payload and "story" in payload:
            payload["user_story"] = payload["story"]
        if "user_story" not in payload:
            text = re.sub(r"^\s*(?:user story|candidate)\s*\d*\s*:\s*", "", text, flags=re.IGNORECASE)
            payload["user_story"] = text
        payload["candidate_number"] = candidate_number
        payload.setdefault("focus", f"Alternative {candidate_number}")
        payload.setdefault("unsupported_assumptions", [])
        candidate = cls._validate_model_payload(UserStoryCandidate, payload, model_name)
        story = candidate.user_story.casefold()
        if (
            not story.startswith("as a ")
            or " i want " not in story
            or " so that " not in story
        ):
            raise InvalidModelOutputError(
                f"User-story candidate {candidate_number} does not follow the standard "
                "'As a / I want / so that' format.",
                model_name,
            )
        return candidate

    @classmethod
    def _normalise_criterion_category(cls, category: Any) -> str:
        if not isinstance(category, str):
            return ""
        key = cls._normalise_label(category)
        aliases = {
            "happy path": "happy_path",
            "happy path success": "happy_path",
            "success": "happy_path",
            "negative": "negative",
            "negative rejection": "negative",
            "rejection": "negative",
            "edge case": "edge_case",
            "edge boundary case": "edge_case",
            "boundary": "edge_case",
            "security concurrency error": "security_concurrency_error",
            "concurrency security error": "security_concurrency_error",
            "concurrency": "security_concurrency_error",
            "security": "security_concurrency_error",
            "failure exception handling": "failure_exception_handling",
            "failure handling": "failure_exception_handling",
            "exception handling": "failure_exception_handling",
        }
        return aliases.get(key, key.replace(" ", "_"))

    @classmethod
    def _parse_labeled_criteria(cls, raw: str) -> list[dict[str, Any]]:
        criteria: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        current_field: str | None = None
        for line in raw.splitlines():
            heading = re.match(r"^\s*AC\s*(\d+)\s+(.+?)\s*:?\s*$", line, re.IGNORECASE)
            if heading:
                if current is not None:
                    criteria.append(current)
                current = {
                    "criteria_id": f"AC{heading.group(1)}",
                    "category": cls._normalise_criterion_category(heading.group(2)),
                    "given": "",
                    "when": "",
                    "then": "",
                }
                current_field = None
                continue
            if current is None:
                continue
            field_match = re.match(r"^\s*(given|when|then)\s*:\s*(.*)$", line, re.IGNORECASE)
            if field_match:
                current_field = field_match.group(1).lower()
                current[current_field] = field_match.group(2).strip()
            elif current_field and line.strip():
                current[current_field] = f"{current[current_field]} {line.strip()}".strip()
        if current is not None:
            criteria.append(current)
        return criteria

    @classmethod
    def _parse_acceptance_criteria(cls, raw: str) -> list[dict[str, Any]]:
        model_name = MODEL_PUBLIC_NAMES["acceptance_criteria"]
        try:
            payload = cls._parse_json_object(raw)
        except InvalidModelOutputError as exc:
            if "JSON object" not in str(exc) and "malformed JSON" not in str(exc):
                raise InvalidModelOutputError(str(exc), model_name) from exc
            category_outputs = cls._parse_labeled_criteria(raw)
        else:
            category_outputs = payload.get("acceptance_criteria", payload.get("criteria"))
            if not isinstance(category_outputs, list):
                raise InvalidModelOutputError(
                    "Acceptance-criteria output must contain an acceptance_criteria array.",
                    model_name,
                )

        criteria: list[dict[str, Any]] = []
        nested_categories: set[str] = set()
        has_nested_criteria = any(
            isinstance(category_output, dict) and isinstance(category_output.get("criteria"), list)
            for category_output in category_outputs
        )
        for category_output in category_outputs:
            if not isinstance(category_output, dict):
                raise InvalidModelOutputError("Each acceptance-criteria category must be an object.", model_name)
            category = cls._normalise_criterion_category(category_output.get("category"))
            nested = category_output.get("criteria")
            if isinstance(nested, list):
                if category not in CRITERIA_CATEGORIES or category in nested_categories:
                    raise InvalidModelOutputError(
                        f"Unknown or duplicate acceptance-criteria category: {category_output.get('category')!r}.",
                        model_name,
                    )
                nested_categories.add(category)
                if not nested:
                    raise InvalidModelOutputError(
                        f"Category {category_output.get('category')!r} contains no criteria.",
                        model_name,
                    )
                criteria.extend(
                    {**item, "category": item.get("category", category)}
                    for item in nested
                    if isinstance(item, dict)
                )
                if len(nested) != sum(isinstance(item, dict) for item in nested):
                    raise InvalidModelOutputError(
                        f"Category {category_output.get('category')!r} contains a non-object criterion.",
                        model_name,
                    )
            else:
                criteria.append(category_output)
        if has_nested_criteria and nested_categories != set(CRITERIA_CATEGORIES):
            missing = sorted(set(CRITERIA_CATEGORIES) - nested_categories)
            raise InvalidModelOutputError(
                f"Acceptance-criteria output is missing categories: {', '.join(missing)}.",
                model_name,
            )
        normalised: list[dict[str, Any]] = []
        seen_categories: set[str] = set()
        for criterion in criteria:
            if not isinstance(criterion, dict):
                raise InvalidModelOutputError("Each acceptance criterion must be an object.", model_name)
            category = cls._normalise_criterion_category(criterion.get("category"))
            if category not in CRITERIA_CATEGORIES:
                raise InvalidModelOutputError(
                    f"Unknown acceptance-criteria category: {criterion.get('category')!r}.",
                    model_name,
                )
            seen_categories.add(category)
            criterion["category"] = category
            criterion.setdefault(
                "unsupported_assumptions",
                criterion.get("assumptions", []),
            )
            normalised.append(criterion)
        if seen_categories != set(CRITERIA_CATEGORIES):
            missing = sorted(set(CRITERIA_CATEGORIES) - seen_categories)
            raise InvalidModelOutputError(
                f"Acceptance-criteria output is missing categories: {', '.join(missing)}.",
                model_name,
            )
        category_order = {category: index for index, category in enumerate(CRITERIA_CATEGORIES)}
        normalised.sort(key=lambda item: category_order[item["category"]])
        for index, criterion in enumerate(normalised, start=1):
            criterion["criteria_id"] = f"AC{index}"
            for field in ("given", "when", "then"):
                value = criterion.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise InvalidModelOutputError(
                        f"AC{index} ({criterion['category']}) is missing a non-empty {field} field.",
                        model_name,
                    )
        return normalised

    @classmethod
    def _parse_validation_warnings(cls, raw: str) -> list[str]:
        try:
            payload = cls._parse_json_object(raw)
        except InvalidModelOutputError:
            return []
        warnings = payload.get("validation_warnings", [])
        if not isinstance(warnings, list) or any(
            not isinstance(warning, str) or not warning.strip()
            for warning in warnings
        ):
            raise InvalidModelOutputError(
                "validation_warnings must be an array of non-empty strings.",
                MODEL_PUBLIC_NAMES["acceptance_criteria"],
            )
        return warnings

    @classmethod
    def _validate_criteria_relevance(
        cls,
        criteria: list[dict[str, Any]],
        selected_story: str,
    ) -> None:
        stop_words = {
            "a", "an", "and", "as", "be", "by", "for", "from", "i", "in", "is",
            "it", "of", "on", "or", "so", "that", "the", "their", "they", "to",
            "want", "when", "who", "with", "user", "system", "should", "will",
        }
        story_terms = {
            word.lower()
            for word in re.findall(r"[a-zA-Z0-9]+", selected_story)
            if len(word) > 2 and word.lower() not in stop_words
        }
        if not story_terms:
            raise InvalidModelOutputError(
                "The selected user story has no meaningful terms to verify criterion relevance.",
                MODEL_PUBLIC_NAMES["acceptance_criteria"],
            )
        for criterion in criteria:
            criterion_text = " ".join(
                str(criterion.get(field, ""))
                for field in ("given", "when", "then")
            )
            criterion_terms = {
                word.lower()
                for word in re.findall(r"[a-zA-Z0-9]+", criterion_text)
                if len(word) > 2 and word.lower() not in stop_words
            }
            if not story_terms.intersection(criterion_terms):
                raise InvalidModelOutputError(
                    f"{criterion['criteria_id']} ({criterion['category']}) has no identifiable overlap "
                    "with the selected user story; review the model output.",
                    MODEL_PUBLIC_NAMES["acceptance_criteria"],
                )

    def generate_project_context(self, request: GenerateContextRequest) -> GenerateContextResponse:
        documents = [
            {
                "document_id": document.document_id,
                "title": document.title,
                "content": document.content,
                "source_reference": document.source_reference,
            }
            for document in request.project_documents
        ]
        domain = request.domain or "Not specified in the validated requirement data."
        prompt = (
            "Generate project context grounded only in the requirement and provided project documents. "
            "Do not invent facts. If a value cannot be supported, return 'Not specified' and list the "
            "missing confirmation in additional_constraints. Return JSON only with these five non-empty "
            "string fields: user_actor, feature_module, business_goal, existing_system_context, "
            "additional_constraints.\n"
            f"Requirement: {request.requirement}\n"
            f"Requirement ID: {request.requirement_id}\n"
            f"Domain: {domain}\n"
            f"Project documents: {json.dumps(documents, ensure_ascii=False)}"
        )
        raw = self._generate_text(
            "project_context",
            prompt,
            self.settings.max_context_tokens,
        )
        context_fields = self._parse_project_context(raw)
        generated_context = "\n".join(
            f"{label}: {getattr(context_fields, key)}"
            for key, label in CONTEXT_FIELDS
        )
        return self._validate_model_payload(
            GenerateContextResponse,
            {
                "requirement_id": request.requirement_id,
                "generated_context": generated_context,
                "context_fields": context_fields.model_dump(),
                "status": "completed",
            },
            MODEL_PUBLIC_NAMES["project_context"],
        )

    def generate_context(self, request: GenerateContextRequest) -> GenerateContextResponse:
        """Backward-compatible method name for the existing API route."""
        return self.generate_project_context(request)

    def generate_user_stories(self, request: GenerateUserStoriesRequest) -> GenerateUserStoriesResponse:
        domain = request.domain or "Not specified in the validated requirement data."
        previous = [candidate.user_story for candidate in (request.previous_candidates or [])]
        candidates: list[UserStoryCandidate] = []
        for candidate_number in range(1, 4):
            prompt = (
                "Write one concise Agile user story in the exact format "
                "'As a [user/actor], I want [goal/feature], so that [business value].' "
                "Use only facts in the validated requirement and confirmed context. Do not invent "
                "unsupported details. Return one story only, preferably as JSON with user_story, "
                "focus, and unsupported_assumptions fields. The story must be meaningfully different "
                "from the previous candidates.\n"
                f"Candidate number: {candidate_number}\n"
                f"Domain: {domain}\n"
                f"Validated requirement: {request.requirement}\n"
                f"Confirmed project context: {request.confirmed_context}\n"
                f"Previous candidates: {json.dumps(previous, ensure_ascii=False)}"
            )
            raw = self._generate_text(
                "user_stories",
                prompt,
                self.settings.max_user_story_tokens,
                num_beams=self.settings.generation_beams,
            )
            candidate = self._parse_user_story(raw, candidate_number)
            candidates.append(candidate)
            previous.append(candidate.user_story)
        return self._validate_model_payload(
            GenerateUserStoriesResponse,
            {
                "requirement_id": request.requirement_id,
                "candidates": [candidate.model_dump() for candidate in candidates],
                "status": "completed",
            },
            MODEL_PUBLIC_NAMES["user_stories"],
        )

    def generate_acceptance_criteria(
        self,
        request: GenerateAcceptanceCriteriaRequest,
    ) -> GenerateAcceptanceCriteriaResponse:
        domain = request.domain or "Not specified in the validated requirement data."
        prompt = (
            "TASK: GENERATE_ACCEPTANCE_CRITERIA\n\n"
            "Return JSON only, with exactly these five category objects in acceptance_criteria: "
            "Happy Path / Success, Negative / Rejection, Edge / Boundary Case, "
            "Concurrency / Security / Error, and Failure / Exception Handling. "
            "Each category object has a criteria array. Each criterion has non-empty given, when, "
            "and then strings where applicable, plus optional assumptions. Never invent business "
            "rules or fill unknown details with examples; if an outcome cannot be grounded in the "
            "inputs, return a validation warning instead of fabricated criteria. Keep all criteria "
            "specific to the selected user story.\n\n"
            f"DOMAIN:\n{domain}\n\n"
            f"VALIDATED REQUIREMENT:\n{request.requirement}\n\n"
            f"CONFIRMED PROJECT CONTEXT:\n{request.confirmed_context}\n\n"
            f"SELECTED USER STORY:\n{request.selected_user_story}\n\n"
            'Expected JSON shape: {"acceptance_criteria":[{"category":"Happy Path / Success",'
            '"criteria":[{"given":"...","when":"...","then":"...","assumptions":[]}]}],'
            '"validation_warnings":[]}'
        )
        raw = self._generate_text(
            "acceptance_criteria",
            prompt,
            self.settings.max_acceptance_criteria_tokens,
            num_beams=self.settings.generation_beams,
        )
        criteria = self._parse_acceptance_criteria(raw)
        self._validate_criteria_relevance(criteria, request.selected_user_story)
        validation_warnings = self._parse_validation_warnings(raw)
        validation_warnings.extend(
            f"{criterion['criteria_id']}: {assumption}"
            for criterion in criteria
            for assumption in criterion["unsupported_assumptions"]
        )
        adapter_weights = self.settings.acceptance_criteria_path / "adapter_model.safetensors"
        if not adapter_weights.is_file():
            adapter_weights = self.settings.acceptance_criteria_path / "adapter_model.bin"
        model_version = hashlib.sha256(adapter_weights.read_bytes()).hexdigest()
        return self._validate_model_payload(
            GenerateAcceptanceCriteriaResponse,
            {
                "requirement_id": request.requirement_id,
                "candidate_id": request.candidate_id,
                "model_version": f"sha256:{model_version}",
                "acceptance_criteria": criteria,
                "validation_warnings": validation_warnings,
                "status": "completed",
            },
            MODEL_PUBLIC_NAMES["acceptance_criteria"],
        )


_service_lock = threading.Lock()
_service: ModelService | None = None


def get_model_service() -> ModelService:
    """Return a process-wide service instance; model weights are loaded by lifespan once."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = ModelService()
    return _service
