"""HTTP endpoints for the independently regenerated SER model workflow."""

from collections.abc import Callable
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import db
from app.ai_schemas import (
    AIEngineStatusResponse,
    ApproveAcceptanceCriteriaRequest,
    ApproveAcceptanceCriteriaResponse,
    ConfirmContextRequest,
    ConfirmContextResponse,
    ContextDocumentsResponse,
    GenerateAcceptanceCriteriaRequest,
    GenerateAcceptanceCriteriaResponse,
    GenerateContextRequest,
    GenerateContextResponse,
    GenerateUserStoriesRequest,
    GenerateUserStoriesResponse,
    RequirementHistoryResponse,
    SaveAcceptanceCriteriaEditsRequest,
    SelectStoryRequest,
    SelectStoryResponse,
)
from app.services.ai_service import (
    AIEngineError,
    AIEngineTimeoutError,
    AIEngineUnavailableError,
    AIModelOutputError,
    get_model_status,
    retry_model_loading,
)
from app.services.ai_workflow import (
    WorkflowConflictError,
    WorkflowNotFoundError,
    approve_acceptance_criteria,
    confirm_context,
    generate_acceptance_criteria,
    generate_context,
    generate_user_stories,
    get_requirement_history,
    list_project_context_documents,
    save_acceptance_criteria_edits,
    select_story,
)

router = APIRouter(tags=["SER AI workflow"])
Result = TypeVar("Result")


@router.get("/ai/model-status", response_model=AIEngineStatusResponse)
def model_status() -> AIEngineStatusResponse:
    return get_model_status()


@router.post("/ai/model-status/retry", response_model=AIEngineStatusResponse)
def retry_model_status() -> AIEngineStatusResponse:
    return retry_model_loading()


@router.get(
    "/ai/requirements/{requirement_id}/history",
    response_model=RequirementHistoryResponse,
)
def requirement_history(
    requirement_id: UUID,
    project_id: UUID,
    session: Annotated[Session, Depends(db.get_session)],
) -> RequirementHistoryResponse:
    try:
        return get_requirement_history(session, requirement_id, project_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except WorkflowConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Refinement history could not be loaded.",
        ) from exc


@router.get(
    "/projects/{project_id}/ai/context-documents",
    response_model=ContextDocumentsResponse,
)
def context_documents(
    project_id: UUID,
    session: Annotated[Session, Depends(db.get_session)],
) -> ContextDocumentsResponse:
    try:
        return list_project_context_documents(session, project_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Project context documents could not be loaded.",
        ) from exc


@router.post(
    "/ai/generate-context",
    response_model=GenerateContextResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_context_route(
    request: GenerateContextRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> GenerateContextResponse:
    return _run(lambda: generate_context(session, request))


@router.post("/ai/confirm-context", response_model=ConfirmContextResponse)
def confirm_context_route(
    request: ConfirmContextRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> ConfirmContextResponse:
    return _run(lambda: confirm_context(session, request))


@router.post(
    "/ai/generate-user-stories",
    response_model=GenerateUserStoriesResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_user_stories_route(
    request: GenerateUserStoriesRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> GenerateUserStoriesResponse:
    return _run(lambda: generate_user_stories(session, request))


@router.post("/ai/select-story", response_model=SelectStoryResponse)
def select_story_route(
    request: SelectStoryRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> SelectStoryResponse:
    return _run(lambda: select_story(session, request))


@router.post(
    "/ai/generate-acceptance-criteria",
    response_model=GenerateAcceptanceCriteriaResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_acceptance_criteria_route(
    request: GenerateAcceptanceCriteriaRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> GenerateAcceptanceCriteriaResponse:
    return _run(lambda: generate_acceptance_criteria(session, request))


@router.post(
    "/ai/regenerate-acceptance-criteria",
    response_model=GenerateAcceptanceCriteriaResponse,
    status_code=status.HTTP_201_CREATED,
)
def regenerate_acceptance_criteria_route(
    request: GenerateAcceptanceCriteriaRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> GenerateAcceptanceCriteriaResponse:
    return _run(lambda: generate_acceptance_criteria(session, request))


@router.post(
    "/ai/approve-acceptance-criteria",
    response_model=ApproveAcceptanceCriteriaResponse,
)
def approve_acceptance_criteria_route(
    request: ApproveAcceptanceCriteriaRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> ApproveAcceptanceCriteriaResponse:
    return _run(lambda: approve_acceptance_criteria(session, request))


@router.post(
    "/ai/save-acceptance-criteria-edits",
    response_model=GenerateAcceptanceCriteriaResponse,
    status_code=status.HTTP_201_CREATED,
)
def save_acceptance_criteria_edits_route(
    request: SaveAcceptanceCriteriaEditsRequest,
    session: Annotated[Session, Depends(db.get_session)],
) -> GenerateAcceptanceCriteriaResponse:
    return _run(lambda: save_acceptance_criteria_edits(session, request))


def _run(operation: Callable[[], Result]) -> Result:
    try:
        return operation()
    except WorkflowNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except WorkflowConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except AIEngineTimeoutError as exc:
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, str(exc)) from exc
    except AIModelOutputError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    except AIEngineUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except AIEngineError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The refinement workflow could not be persisted.",
        ) from exc
