"""Contracts for the staged, multi-model AI refinement workflow."""

from typing import Literal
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
    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_criterion_ids(self) -> "GenerateAcceptanceCriteriaResponse":
        ids = [criterion.criteria_id for criterion in self.acceptance_criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("Acceptance-criteria IDs must be unique.")
        return self


class ModelAcceptanceCriteriaResponse(StrictModel):
    requirement_id: str
    candidate_id: str
    acceptance_criteria: list[AcceptanceCriterionOutput] = Field(min_length=1, max_length=100)
    status: Literal["completed"]
