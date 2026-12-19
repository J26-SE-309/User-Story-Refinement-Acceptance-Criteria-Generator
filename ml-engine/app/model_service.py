"""Load and run the three independent, locally fine-tuned SER models."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.schemas import (
    GenerateAcceptanceCriteriaRequest,
    GenerateAcceptanceCriteriaResponse,
    GenerateContextRequest,
    GenerateContextResponse,
    GenerateUserStoriesRequest,
    GenerateUserStoriesResponse,
    ModelHealth,
)

logger = logging.getLogger(__name__)


class ModelServiceError(RuntimeError):
    """Base error for model loading and inference failures."""


class ModelUnavailableError(ModelServiceError):
    """A model or its required base model is unavailable."""


class ModelInferenceError(ModelServiceError):
    """Model inference failed."""


class InvalidModelOutputError(ModelServiceError):
    """Generated output is empty, malformed, or violates the JSON contract."""


@dataclass
class LoadedModel:
    tokenizer: Any
    model: Any
    architecture: str
    device: str
    lock: threading.Lock


class ModelService:
    """Holds exactly one loaded instance of each configured fine-tuned model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._models: dict[str, LoadedModel] = {}
        self._health: dict[str, ModelHealth] = {}
        self._load_lock = threading.Lock()
        self._device = "cpu"

    @property
    def device(self) -> str:
        return self._device

    def load_all(self) -> None:
        """Attempt one load per model; health reports individual failures explicitly."""
        with self._load_lock:
            if self._health and all(model.loaded for model in self._health.values()):
                return

            import torch

            if self.settings.model_device == "cuda" and not torch.cuda.is_available():
                raise ModelUnavailableError(
                    "MODEL_DEVICE=cuda was requested but CUDA is unavailable."
                )
            self._device = (
                "cuda"
                if self.settings.model_device == "cuda"
                or (self.settings.model_device == "auto" and torch.cuda.is_available())
                else "cpu"
            )

            configured = {
                "project_context": self.settings.project_context_path,
                "user_stories": self.settings.user_story_path,
                "acceptance_criteria": self.settings.acceptance_criteria_path,
            }
            for name, path in configured.items():
                if name in self._models:
                    continue
                try:
                    loaded, architecture = self._load_one(path)
                    self._models[name] = loaded
                    self._health[name] = ModelHealth(
                        loaded=True,
                        path=str(path),
                        architecture=architecture,
                        device=self._device,
                    )
                    logger.info("Loaded %s model from %s (%s on %s)", name, path, architecture, self._device)
                except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    message = f"Could not load {name} model at '{path}': {exc}"
                    self._health[name] = ModelHealth(
                        loaded=False,
                        path=str(path),
                        device=self._device,
                        error=message,
                    )
                    logger.exception(message)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self._health and all(item.loaded for item in self._health.values()) else "degraded",
            "device": self._device,
            "models": {name: item.model_dump() for name, item in self._health.items()},
        }

    def _load_one(self, path: Path) -> tuple[LoadedModel, str]:
        if not path.is_dir():
            raise ModelUnavailableError(f"Model directory does not exist: {path}")

        import torch
        from peft import PeftModel
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        adapter_config_path = path / "adapter_config.json"
        is_adapter = adapter_config_path.is_file()
        base_model: str | None = None
        if is_adapter:
            adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
            base_model = adapter_config.get("base_model_name_or_path")
            if not isinstance(base_model, str) or not base_model.strip():
                raise ModelUnavailableError(f"{adapter_config_path} does not name a base model.")
            base_path = self.settings.resolve_path(Path(base_model))
            model_source = str(base_path) if base_path.is_dir() else base_model
            try:
                config = AutoConfig.from_pretrained(
                    str(model_source),
                    local_files_only=self.settings.model_local_files_only,
                    **self._cache_kwargs(),
                )
            except OSError as exc:
                raise ModelUnavailableError(
                    f"Required base model '{base_model}' configuration is unavailable. "
                    "Cache the base model or enable Hugging Face access."
                ) from exc
        else:
            config_path = path / "config.json"
            if not config_path.is_file():
                raise ModelUnavailableError(f"Missing Hugging Face config: {config_path}")
            model_source = str(path)
            config = AutoConfig.from_pretrained(str(path), local_files_only=True)

        encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))
        architecture = "seq2seq" if encoder_decoder else "causal"
        task_type = adapter_config.get("task_type") if is_adapter else None
        expected_task = "SEQ_2_SEQ_LM" if encoder_decoder else "CAUSAL_LM"
        if task_type and task_type != expected_task:
            raise ModelUnavailableError(
                f"Adapter task_type={task_type!r} conflicts with its base architecture ({expected_task})."
            )

        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_class = AutoModelForSeq2SeqLM if encoder_decoder else AutoModelForCausalLM
        model_kwargs: dict[str, Any] = {
            "dtype": torch.float16 if self._device == "cuda" else torch.float32,
        }
        if is_adapter:
            model_kwargs.update(
                local_files_only=self.settings.model_local_files_only,
                **self._cache_kwargs(),
            )
        else:
            model_kwargs["local_files_only"] = True

        try:
            base_model_instance = model_class.from_pretrained(str(model_source), **model_kwargs)
        except OSError as exc:
            if is_adapter:
                raise ModelUnavailableError(
                    f"Required base model '{base_model}' weights are unavailable. "
                    "Cache the base model or enable Hugging Face access."
                ) from exc
            raise
        if is_adapter:
            model = PeftModel.from_pretrained(
                base_model_instance,
                str(path),
                is_trainable=False,
                local_files_only=True,
            )
        else:
            model = base_model_instance

        model.to(self._device)
        model.eval()
        return LoadedModel(tokenizer, model, architecture, self._device, threading.Lock()), architecture

    def _cache_kwargs(self) -> dict[str, str]:
        cache_dir = self.settings.resolved_cache_dir
        return {"cache_dir": str(cache_dir)} if cache_dir else {}

    def _required_model(self, name: str) -> LoadedModel:
        model = self._models.get(name)
        if model is not None:
            return model
        health = self._health.get(name)
        reason = health.error if health and health.error else "Model loading has not completed."
        raise ModelUnavailableError(reason)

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
                raise InvalidModelOutputError(f"{model_name} model returned an empty generation.")
            return result
        except InvalidModelOutputError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise ModelInferenceError(f"Inference failed for {model_name}: {exc}") from exc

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
    def _validate_model_payload(model: type, payload: dict[str, Any]) -> Any:
        try:
            return model.model_validate(payload)
        except (ValueError, TypeError) as exc:
            raise InvalidModelOutputError(f"Model JSON does not match the response schema: {exc}") from exc

    def generate_context(self, request: GenerateContextRequest) -> GenerateContextResponse:
        documents = [
            {
                "document_id": document.document_id,
                "title": document.title,
                "content": document.content,
                "source_reference": document.source_reference,
            }
            for document in request.project_documents
        ]
        prompt = (
            "Generate concise, evidence-grounded project context for the requirement. "
            "Do not invent facts; distinguish explicit evidence from uncertainty. "
            'Return JSON only: {"generated_context":"..."}.\n'
            f"Requirement: {request.requirement}\n"
            f"Project documents: {json.dumps(documents, ensure_ascii=False)}"
        )
        raw = self._generate_text(
            "project_context",
            prompt,
            self.settings.max_context_tokens,
        )
        payload = self._parse_json_object(raw)
        return self._validate_model_payload(
            GenerateContextResponse,
            {
                "requirement_id": request.requirement_id,
                "generated_context": payload.get("generated_context"),
                "status": "completed",
            },
        )

    def generate_user_stories(self, request: GenerateUserStoriesRequest) -> GenerateUserStoriesResponse:
        previous = [
            candidate.model_dump()
            for candidate in (request.previous_candidates or [])
        ]
        prompt = (
            "Generate exactly three distinct Agile user-story candidates. Use only the requirement "
            "and confirmed context. If previous candidates are provided, make all three alternatives "
            "meaningfully different from them. Do not change or regenerate context. "
            'Return JSON only with this shape: {"candidates":[{"candidate_number":1,'
            '"user_story":"...","focus":"...","unsupported_assumptions":[]},'
            '{"candidate_number":2,"user_story":"...","focus":"...","unsupported_assumptions":[]},'
            '{"candidate_number":3,"user_story":"...","focus":"...","unsupported_assumptions":[]}]}.\n'
            f"Requirement: {request.requirement}\n"
            f"Confirmed context: {request.confirmed_context}\n"
            f"Previous candidates: {json.dumps(previous, ensure_ascii=False)}"
        )
        raw = self._generate_text(
            "user_stories",
            prompt,
            self.settings.max_user_story_tokens,
            num_beams=self.settings.generation_beams,
        )
        payload = self._parse_json_object(raw)
        return self._validate_model_payload(
            GenerateUserStoriesResponse,
            {
                "requirement_id": request.requirement_id,
                "candidates": payload.get("candidates"),
                "status": "completed",
            },
        )

    def generate_acceptance_criteria(
        self,
        request: GenerateAcceptanceCriteriaRequest,
    ) -> GenerateAcceptanceCriteriaResponse:
        prompt = (
            "Generate testable acceptance criteria only for the selected user story. "
            "Use the original requirement and confirmed context as evidence. Do not change or rewrite "
            "the selected story. Return a JSON object with an acceptance_criteria array. Each criterion "
            "must have criteria_id, category, given, when, then, and unsupported_assumptions fields. "
            "Use only these category values: happy_path, negative, edge_case, "
            "security_concurrency_error, failure_exception_handling. Return JSON only.\n"
            f"Requirement: {request.requirement}\n"
            f"Confirmed context: {request.confirmed_context}\n"
            f"Selected user story: {request.selected_user_story}"
        )
        raw = self._generate_text(
            "acceptance_criteria",
            prompt,
            self.settings.max_acceptance_criteria_tokens,
            num_beams=self.settings.generation_beams,
        )
        payload = self._parse_json_object(raw)
        return self._validate_model_payload(
            GenerateAcceptanceCriteriaResponse,
            {
                "requirement_id": request.requirement_id,
                "candidate_id": request.candidate_id,
                "acceptance_criteria": payload.get("acceptance_criteria"),
                "status": "completed",
            },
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
