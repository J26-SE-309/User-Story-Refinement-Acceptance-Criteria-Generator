"""Validated API contracts for context, story, and acceptance-criteria generation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectDocument(StrictModel):
    document_id: str | None = Field(default=None, min_length=1, max_length=200)
    title: str | None = Field(default=None, min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=50_000)
    source_reference: str | None = Field(default=None, max_length=1_000)


class GenerateContextRequest(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=200)
    requirement: str = Field(min_length=1, max_length=20_000)
    domain: str | None = Field(default=None, max_length=500)
    project_documents: list[ProjectDocument] = Field(default_factory=list, max_length=100)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)


class ProjectContextFields(StrictModel):
    user_actor: str = Field(min_length=1, max_length=5_000)
    feature_module: str = Field(min_length=1, max_length=5_000)
    business_goal: str = Field(min_length=1, max_length=5_000)
    existing_system_context: str = Field(min_length=1, max_length=5_000)
    additional_constraints: str = Field(min_length=1, max_length=5_000)


class GenerateContextResponse(StrictModel):
    requirement_id: str
    generated_context: str = Field(min_length=1)
    context_fields: ProjectContextFields
    status: Literal["completed"]


class UserStoryCandidate(StrictModel):
    candidate_number: int = Field(ge=1, le=3)
    user_story: str = Field(min_length=1, max_length=5_000)
    focus: str = Field(min_length=1, max_length=1_000)
    unsupported_assumptions: list[str] = Field(default_factory=list, max_length=50)


class GenerateUserStoriesRequest(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=200)
    requirement: str = Field(min_length=1, max_length=20_000)
    confirmed_context: str = Field(min_length=1, max_length=20_000)
    domain: str | None = Field(default=None, max_length=500)
    previous_candidates: list[UserStoryCandidate] | None = Field(default=None, max_length=3)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)


class GenerateUserStoriesResponse(StrictModel):
    requirement_id: str
    candidates: list[UserStoryCandidate] = Field(min_length=3, max_length=3)
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_candidate_set(self) -> "GenerateUserStoriesResponse":
        numbers = [candidate.candidate_number for candidate in self.candidates]
        if sorted(numbers) != [1, 2, 3]:
            raise ValueError("Candidates must be numbered 1, 2, and 3.")
        normalized_stories = [
            " ".join(candidate.user_story.casefold().split())
            for candidate in self.candidates
        ]
        if len(set(normalized_stories)) != 3:
            raise ValueError("User-story candidates must be distinct.")
        if any(
            not candidate.user_story.casefold().startswith("as a ")
            or " i want " not in candidate.user_story.casefold()
            or " so that " not in candidate.user_story.casefold()
            for candidate in self.candidates
        ):
            raise ValueError("Each candidate must follow the standard As a/I want/so that story format.")
        return self


class AcceptanceCriterion(StrictModel):
    criteria_id: str = Field(min_length=1, max_length=100)
    category: Literal[
        "happy_path",
        "negative",
        "edge_case",
        "security_concurrency_error",
        "failure_exception_handling",
    ]
    given: str = Field(min_length=1, max_length=5_000)
    when: str = Field(min_length=1, max_length=5_000)
    then: str = Field(min_length=1, max_length=5_000)
    unsupported_assumptions: list[str] = Field(default_factory=list, max_length=50)


class GenerateAcceptanceCriteriaRequest(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=200)
    candidate_id: str = Field(min_length=1, max_length=200)
    requirement: str = Field(min_length=1, max_length=20_000)
    confirmed_context: str = Field(min_length=1, max_length=20_000)
    selected_user_story: str = Field(min_length=1, max_length=5_000)
    domain: str | None = Field(default=None, max_length=500)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)


class GenerateAcceptanceCriteriaResponse(StrictModel):
    requirement_id: str
    candidate_id: str
    model_version: str
    acceptance_criteria: list[AcceptanceCriterion] = Field(min_length=1, max_length=100)
    validation_warnings: list[str] = Field(default_factory=list, max_length=100)
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_criteria_set(self) -> "GenerateAcceptanceCriteriaResponse":
        ids = [criterion.criteria_id for criterion in self.acceptance_criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("Acceptance-criteria IDs must be unique.")
        expected = {
            "happy_path",
            "negative",
            "edge_case",
            "security_concurrency_error",
            "failure_exception_handling",
        }
        categories = [criterion.category for criterion in self.acceptance_criteria]
        if set(categories) != expected:
            raise ValueError("Acceptance criteria must include each of the five required categories.")
        return self


class ModelHealth(StrictModel):
    model_name: str = ""
    model_path: str = ""
    adapter_directory: str = ""
    base_model: str | None = None
    base_model_path: str | None = None
    adapter_available: bool = False
    base_checkpoint_available: bool = False
    checkpoint_available: bool = False
    loading: bool = False
    loaded: bool = False
    ready: bool = False
    architecture: str | None = None
    device: str | None = None
    error: str | None = None


class HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    device: str
    models: dict[str, ModelHealth]
