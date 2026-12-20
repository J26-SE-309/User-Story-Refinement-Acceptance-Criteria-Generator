"""Contracts for the staged, multi-model AI refinement workflow."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectContextDocument(StrictModel):
    document_id: UUID | None = None
    title: str | None = Field(default=None, min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=50_000)
    source_reference: str | None = Field(default=None, max_length=1_000)


class ContextDocumentsResponse(StrictModel):
    project_id: UUID
    documents: list[ProjectContextDocument]


class AIModelAvailability(StrictModel):
    project_context: bool
    user_stories: bool
    acceptance_criteria: bool


class AIModelReadiness(StrictModel):
    model_name: str
    model_path: str = ""
    adapter_directory: str = ""
    base_model: str | None = None
    base_model_path: str | None = None
    architecture: str | None = None
    adapter_available: bool = False
    base_checkpoint_available: bool = False
    checkpoint_available: bool = False
    loading: bool = False
    loaded: bool = False
    ready: bool = False
    device: str | None = None
    error: str | None = None


class AIEngineStatusResponse(StrictModel):
    status: Literal["ready", "degraded", "unreachable"]
    models: AIModelAvailability
    model_details: dict[str, AIModelReadiness] = Field(default_factory=dict)
    message: str | None = None


class SavedContextVersion(StrictModel):
    context_id: UUID
    title: str
    content: str
    source_type: str
    created_at: datetime


class SavedAcceptanceCriterion(StrictModel):
    criteria_id: UUID
    category: str
    given: str
    when: str
    then: str
    criterion_order: int


class SavedStoryCandidate(StrictModel):
    candidate_id: UUID
    candidate_number: int
    user_story: str
    candidate_rank: int
    selected: bool
    candidate_status: str
    focus: str = ""
    unsupported_assumptions: list[str] = Field(default_factory=list)
    acceptance_criteria: list[SavedAcceptanceCriterion] = Field(default_factory=list)


class SavedGenerationRun(StrictModel):
    generation_run_id: UUID
    model_name: str
    model_version: str
    prompt_version: str
    generation_parameters: dict[str, Any] = Field(default_factory=dict)
    status: str
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    candidates: list[SavedStoryCandidate] = Field(default_factory=list)


class SavedRefinementSession(StrictModel):
    session_id: UUID
    project_context: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime
    contexts: list[SavedContextVersion] = Field(default_factory=list)
    generations: list[SavedGenerationRun] = Field(default_factory=list)


class RequirementHistoryResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    sessions: list[SavedRefinementSession] = Field(default_factory=list)


class GenerateContextRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    requirement: str = Field(min_length=1, max_length=20_000)
    project_documents: list[ProjectContextDocument] = Field(default_factory=list, max_length=100)


class GenerateContextResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    generated_context: str = Field(min_length=1)
    status: Literal["completed"]


class ModelContextResponse(StrictModel):
    requirement_id: str
    generated_context: str = Field(min_length=1)
    context_fields: dict[str, str] | None = None
    status: Literal["completed"]


class ConfirmContextRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    confirmed_context: str = Field(min_length=1, max_length=20_000)


class ConfirmContextResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    confirmed_context: str
    status: Literal["confirmed"]


class PreviousCandidate(StrictModel):
    candidate_number: int = Field(ge=1, le=3)
    user_story: str = Field(min_length=1, max_length=5_000)
    focus: str = Field(min_length=1, max_length=1_000)
    unsupported_assumptions: list[str] = Field(default_factory=list, max_length=50)


class StoryCandidateOutput(PreviousCandidate):
    candidate_id: UUID
    story_id: str


class GenerateUserStoriesRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    requirement: str = Field(min_length=1, max_length=20_000)
    confirmed_context: str = Field(min_length=1, max_length=20_000)
    previous_candidates: list[PreviousCandidate] | None = Field(default=None, max_length=3)


class GenerateUserStoriesResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    generation_run_id: UUID
    candidates: list[StoryCandidateOutput] = Field(min_length=3, max_length=3)
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_candidate_set(self) -> "GenerateUserStoriesResponse":
        if sorted(candidate.candidate_number for candidate in self.candidates) != [1, 2, 3]:
            raise ValueError("Candidate numbers must be 1, 2, and 3.")
        if len({candidate.user_story.casefold().strip() for candidate in self.candidates}) != 3:
            raise ValueError("Candidate user stories must be distinct.")
        return self


class SelectStoryRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    candidate_id: UUID
    confirmed_context: str = Field(min_length=1, max_length=20_000)
    selected_user_story: str = Field(min_length=1, max_length=5_000)
    focus: str = Field(min_length=1, max_length=1_000)
    unsupported_assumptions: list[str] = Field(default_factory=list, max_length=50)


class SelectStoryResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    candidate_id: UUID
    story_id: str
    candidate_number: int
    user_story: str
    focus: str
    unsupported_assumptions: list[str] = Field(default_factory=list)
    selected: Literal[True]


class ModelStoryCandidate(PreviousCandidate):
    pass


class ModelUserStoriesResponse(StrictModel):
    requirement_id: str
    candidates: list[ModelStoryCandidate] = Field(min_length=3, max_length=3)
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_candidate_set(self) -> "ModelUserStoriesResponse":
        if sorted(candidate.candidate_number for candidate in self.candidates) != [1, 2, 3]:
            raise ValueError("Candidate numbers must be 1, 2, and 3.")
        if len({candidate.user_story.casefold().strip() for candidate in self.candidates}) != 3:
            raise ValueError("Candidate user stories must be distinct.")
        return self


AcceptanceCategory = Literal[
    "happy_path",
    "negative",
    "edge_case",
    "security_concurrency_error",
    "failure_exception_handling",
]


class AcceptanceCriterionOutput(StrictModel):
    criteria_id: str = Field(min_length=1, max_length=100)
    category: AcceptanceCategory
    given: str = Field(min_length=1, max_length=5_000)
    when: str = Field(min_length=1, max_length=5_000)
    then: str = Field(min_length=1, max_length=5_000)
    unsupported_assumptions: list[str] = Field(default_factory=list, max_length=50)


class GenerateAcceptanceCriteriaRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    context_id: UUID
    candidate_id: UUID
    requirement: str = Field(min_length=1, max_length=20_000)
    confirmed_context: str = Field(min_length=1, max_length=20_000)
    selected_user_story: str = Field(min_length=1, max_length=5_000)
    domain: str | None = Field(default=None, max_length=500)


class SaveAcceptanceCriteriaEditsRequest(GenerateAcceptanceCriteriaRequest):
    acceptance_criteria: list[AcceptanceCriterionOutput] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_criterion_ids(self) -> "SaveAcceptanceCriteriaEditsRequest":
        ids = [criterion.criteria_id for criterion in self.acceptance_criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("Acceptance-criteria IDs must be unique.")
        return self


class GenerateAcceptanceCriteriaResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    candidate_id: UUID
    criteria_version_id: UUID
    generation_run_id: UUID
    acceptance_criteria: list[AcceptanceCriterionOutput] = Field(min_length=1, max_length=100)
    validation_warnings: list[str] = Field(default_factory=list, max_length=100)
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_criterion_ids(self) -> "GenerateAcceptanceCriteriaResponse":
        ids = [criterion.criteria_id for criterion in self.acceptance_criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("Acceptance-criteria IDs must be unique.")
        return self


class ApproveAcceptanceCriteriaRequest(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    criteria_version_id: UUID
    reviewer: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=4_000)


class ApproveAcceptanceCriteriaResponse(StrictModel):
    requirement_id: UUID
    project_id: UUID
    session_id: UUID
    criteria_version_id: UUID
    generation_run_id: UUID
    reviewer: str
    status: Literal["approved"]


class ModelAcceptanceCriteriaResponse(StrictModel):
    requirement_id: str
    candidate_id: str
    model_version: str
    acceptance_criteria: list[AcceptanceCriterionOutput] = Field(min_length=1, max_length=100)
    validation_warnings: list[str] = Field(default_factory=list, max_length=100)
    status: Literal["completed"]
