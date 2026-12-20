from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import Requirement, RequirementProject
from app.schemas import (
    RequirementCreate,
    RequirementProjectResponse,
    RequirementResponse,
    RequirementUpdate,
    RequirementValidationUpdate,
)

router = APIRouter(prefix="/requirements", tags=["requirements"])
project_requirements_router = APIRouter(tags=["requirements"])


def _requirement_response(item: Requirement) -> RequirementResponse:
    return RequirementResponse(
        requirement_id=item.requirement_id,
        project_id=item.project_id,
        title=item.title,
        description=item.description,
        priority=item.priority,
        validation_status=item.validation_status,
        created_at=item.created_at.isoformat(),
        updated_at=item.updated_at.isoformat(),
    )


@router.get("/projects", response_model=list[RequirementProjectResponse])
def list_requirement_projects(
    session: Annotated[Session, Depends(get_session)],
) -> list[RequirementProjectResponse]:
    try:
        projects = session.scalars(select(RequirementProject).order_by(RequirementProject.project_name)).all()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The story-refinement database is unavailable. Check the backend database connection settings.",
        ) from exc
    return [
        RequirementProjectResponse(project_id=project.project_id, project_name=project.project_name)
        for project in projects
    ]


@router.get("", response_model=list[RequirementResponse])
def list_requirements(
    session: Annotated[Session, Depends(get_session)],
    project_id: UUID | None = None,
    validation_status: str | None = None,
) -> list[RequirementResponse]:
    query = select(Requirement)
    if project_id is not None:
        query = query.where(Requirement.project_id == project_id)
    if validation_status is not None:
        if validation_status not in {"draft", "validated", "rejected"}:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Invalid requirement validation status.")
        query = query.where(Requirement.validation_status == validation_status)
    try:
        rows = session.scalars(query.order_by(Requirement.created_at.desc(), Requirement.requirement_id)).all()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The story-refinement database is unavailable. Check the backend database connection settings.",
        ) from exc
    return [_requirement_response(item) for item in rows]


@router.post("", response_model=RequirementResponse, status_code=status.HTTP_201_CREATED)
def create_requirement(
    request: RequirementCreate,
    session: Annotated[Session, Depends(get_session)],
) -> RequirementResponse:
    if session.get(RequirementProject, request.project_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found.")
    item = Requirement(
        project_id=request.project_id,
        title=request.title.strip(),
        description=request.description.strip(),
        priority=request.priority,
        validation_status="draft",
    )
    session.add(item)
    try:
        session.commit()
        session.refresh(item)
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "The requirement could not be saved.") from exc
    return _requirement_response(item)


@router.get("/{requirement_id}", response_model=RequirementResponse)
def get_requirement(
    requirement_id: UUID,
    session: Annotated[Session, Depends(get_session)],
) -> RequirementResponse:
    item = session.get(Requirement, requirement_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Requirement not found.")
    return _requirement_response(item)


@router.patch("/{requirement_id}", response_model=RequirementResponse)
def update_requirement(
    requirement_id: UUID,
    request: RequirementUpdate,
    session: Annotated[Session, Depends(get_session)],
) -> RequirementResponse:
    item = session.get(Requirement, requirement_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Requirement not found.")
    if item.validation_status != "draft":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only draft requirements can be edited.")
    changes = request.model_dump(exclude_unset=True, exclude_none=True)
    if not changes:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "At least one requirement field must be provided.")
    for field, value in changes.items():
        setattr(item, field, value.strip() if isinstance(value, str) else value)
    try:
        session.commit()
        session.refresh(item)
    except SQLAlchemyError as exc:
        session.rollback()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Requirement update failed.") from exc
    return _requirement_response(item)


@router.patch("/{requirement_id}/validation", response_model=RequirementResponse)
def update_requirement_validation(
    requirement_id: UUID,
    request: RequirementValidationUpdate,
    session: Annotated[Session, Depends(get_session)],
) -> RequirementResponse:
    item = session.get(Requirement, requirement_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Requirement not found.")
    if item.validation_status != "draft":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only draft requirements can be validated or rejected.")
    item.validation_status = request.validation_status
    try:
        session.commit()
        session.refresh(item)
    except SQLAlchemyError as exc:
        session.rollback()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Requirement validation update failed.") from exc
    return _requirement_response(item)


@project_requirements_router.get("/projects/{project_id}/requirements", response_model=list[RequirementResponse])
def list_project_requirements(
    project_id: UUID,
    session: Annotated[Session, Depends(get_session)],
) -> list[RequirementResponse]:
    rows = session.scalars(
        select(Requirement)
        .where(Requirement.project_id == project_id)
        .order_by(Requirement.created_at.desc(), Requirement.requirement_id)
    ).all()
    return [_requirement_response(item) for item in rows]
