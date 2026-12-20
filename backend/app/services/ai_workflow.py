"""Persistence and orchestration for the versioned SER AI workflow."""

import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.types import Uuid

from app.ai_schemas import (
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
    ProjectContextDocument,
    RequirementHistoryResponse,
    SaveAcceptanceCriteriaEditsRequest,
    SavedAcceptanceCriterion,
    SavedContextVersion,
    SavedGenerationRun,
    SavedRefinementSession,
    SavedStoryCandidate,
    SelectStoryRequest,
    SelectStoryResponse,
    StoryCandidateOutput,
)
from app.models import Requirement
from app.services import ai_service
from app.services.ai_service import AIEngineError, AIModelOutputError


class WorkflowNotFoundError(LookupError):
    """A requirement, session, context, or candidate does not exist in this project."""


class WorkflowConflictError(ValueError):
    """The requirement or confirmed context does not match the stored version."""


UUID_BIND = Uuid(as_uuid=True)


def _validated_requirement(
    session: Session,
    requirement_id: UUID,
    project_id: UUID,
    supplied_requirement: str,
) -> Requirement:
    requirement = session.get(Requirement, requirement_id)
    if requirement is None or requirement.project_id != project_id:
        raise WorkflowNotFoundError("Validated requirement not found.")
    if requirement.validation_status != "validated":
        raise WorkflowConflictError("Requirement must be validated before generation.")
    if requirement.description.strip() != supplied_requirement.strip():
        raise WorkflowConflictError("The submitted requirement differs from the stored requirement.")
    return requirement


def _session_for_requirement(
    session: Session,
    session_id: UUID,
    requirement_id: UUID,
    project_id: UUID,
) -> dict:
    row = session.execute(
        text(
            """
            SELECT rs.session_id, rs.project_context, r.project_id, r.created_by, r.description
            FROM refinement_sessions AS rs
            JOIN requirements AS r ON r.requirement_id = rs.requirement_id
            WHERE rs.session_id = :session_id
              AND rs.requirement_id = :requirement_id
              AND r.project_id = :project_id
            """
        ),
        {
            "session_id": session_id,
            "requirement_id": requirement_id,
            "project_id": project_id,
        },
    ).mappings().one_or_none()
    if row is None:
        raise WorkflowNotFoundError("Refinement session not found.")
    return dict(row)


def _context_version_content(
    session: Session,
    session_id: UUID,
    context_id: UUID,
    project_id: UUID,
) -> str:
    row = session.execute(
        text(
            """
            SELECT content
            FROM project_context_documents
            WHERE context_id = :context_id
              AND project_id = :project_id
              AND source_reference LIKE :session_prefix
            """
        ),
        {
            "context_id": context_id,
            "project_id": project_id,
            "session_prefix": f"ser://sessions/{session_id}/contexts/%",
        },
    ).mappings().one_or_none()
    if row is None:
        raise WorkflowNotFoundError("Context version not found for this session and project.")
    return row["content"]


def _validate_context_version(
    session: Session,
    session_id: UUID,
    context_id: UUID,
    project_id: UUID,
    confirmed_context: str,
) -> None:
    if _context_version_content(session, session_id, context_id, project_id) != confirmed_context:
        raise WorkflowConflictError("The submitted context differs from the confirmed context version.")


def _create_generation_run(
    session: Session,
    session_id: UUID,
    model_name: str,
    request_type: str,
    parameters: dict,
    model_version: str = "local-finetune",
) -> UUID:
    run_id = uuid4()
    session.execute(
        text(
            """
            INSERT INTO generation_runs (
                generation_run_id, session_id, model_name, model_version,
                prompt_version, generation_parameters, status
            ) VALUES (
                :run_id, :session_id, :model_name, :model_version,
                :prompt_version, CAST(:parameters AS jsonb), 'pending'
            )
            """
        ),
        {
            "run_id": run_id,
            "session_id": session_id,
            "model_name": model_name,
            "model_version": model_version,
            "prompt_version": "ser-v1",
            "parameters": json.dumps({"request_type": request_type, **parameters}),
        },
    )
    session.commit()
    return run_id


def _mark_generation_failed(session: Session, run_id: UUID, error: Exception) -> None:
    session.rollback()
    session.execute(
        text(
            """
            UPDATE generation_runs
            SET status = 'failed', error_message = :message, completed_at = CURRENT_TIMESTAMP
            WHERE generation_run_id = :run_id
            """
        ),
        {"run_id": run_id, "message": str(error)[:4_000]},
    )
    session.commit()


def _mark_generation_completed(
    session: Session,
    run_id: UUID,
    parameters: dict | None = None,
    model_version: str | None = None,
) -> None:
    if parameters is None and model_version is None:
        session.execute(
            text(
                """
                UPDATE generation_runs
                SET status = 'completed', completed_at = CURRENT_TIMESTAMP
                WHERE generation_run_id = :run_id
                """
            ),
            {"run_id": run_id},
        )
    else:
        session.execute(
            text(
                """
                UPDATE generation_runs
                SET status = 'completed', completed_at = CURRENT_TIMESTAMP,
                    generation_parameters = COALESCE(CAST(:parameters AS jsonb), generation_parameters),
                    model_version = COALESCE(:model_version, model_version)
                WHERE generation_run_id = :run_id
                """
            ),
            {
                "run_id": run_id,
                "parameters": json.dumps(parameters) if parameters is not None else None,
                "model_version": model_version,
            },
        )
    session.commit()


def _record_assumption_warnings(
    session: Session,
    candidate_id: UUID,
    assumptions: list[str],
) -> None:
    for assumption in assumptions:
        if assumption.strip():
            session.execute(
                text(
                    """
                    INSERT INTO assumption_warnings (
                        warning_id, candidate_id, warning_text, warning_type,
                        severity, evidence_text, source_type, resolution_status
                    ) VALUES (
                        :warning_id, :candidate_id, :warning_text, 'unsupported_assumption',
                        'medium', :evidence_text, 'other', 'unresolved'
                    )
                    """
                ),
                {
                    "warning_id": uuid4(),
                    "candidate_id": candidate_id,
                    "warning_text": assumption.strip(),
                    "evidence_text": "Flagged by the fine-tuned model; requires human review.",
                },
            )


def _mark_previous_criteria_versions_outdated(
    session: Session,
    session_id: UUID,
    selected_candidate_id: UUID,
) -> None:
    session.execute(
        text(
            """
            UPDATE story_candidates
            SET candidate_status = CASE
                    WHEN candidate_status = 'approved' THEN 'approved_outdated'
                    ELSE 'outdated'
                END,
                selected = false
            WHERE session_id = :session_id
              AND candidate_id <> :selected_candidate_id
              AND candidate_id IN (
                  SELECT ac.candidate_id
                  FROM acceptance_criteria AS ac
                  JOIN story_candidates AS previous
                    ON previous.candidate_id = ac.candidate_id
                  WHERE previous.session_id = :session_id
              )
              AND candidate_status NOT IN ('outdated', 'approved_outdated')
            """
        ).bindparams(bindparam("session_id", type_=UUID_BIND)),
        {
            "session_id": session_id,
            "selected_candidate_id": selected_candidate_id,
        },
    )


def list_project_context_documents(session: Session, project_id: UUID) -> ContextDocumentsResponse:
    rows = session.execute(
        text(
            """
            SELECT context_id, title, content, source_reference
            FROM project_context_documents
            WHERE project_id = :project_id
              AND (source_reference IS NULL OR source_reference NOT LIKE 'ser://sessions/%')
            ORDER BY created_at, context_id
            """
        ),
        {"project_id": project_id},
    ).mappings().all()
    return ContextDocumentsResponse(
        project_id=project_id,
        documents=[
            ProjectContextDocument(
                document_id=row["context_id"],
                title=row["title"],
                content=row["content"],
                source_reference=row["source_reference"],
            )
            for row in rows
        ],
    )


def get_requirement_history(
    session: Session,
    requirement_id: UUID,
    project_id: UUID,
) -> RequirementHistoryResponse:
    requirement = session.get(Requirement, requirement_id)
    if requirement is None:
        raise WorkflowNotFoundError("Validated requirement not found.")
    _validated_requirement(session, requirement_id, project_id, requirement.description)

    session_rows = session.execute(
        text(
            """
            SELECT session_id, project_context, status, created_at, updated_at
            FROM refinement_sessions
            WHERE requirement_id = :requirement_id
            ORDER BY created_at DESC, session_id
            """
        ).bindparams(bindparam("requirement_id", type_=UUID_BIND)),
        {"requirement_id": requirement_id},
    ).mappings().all()
    histories: list[SavedRefinementSession] = []
    for session_row in session_rows:
        session_id = UUID(str(session_row["session_id"]))
        context_rows = session.execute(
            text(
                """
                SELECT context_id, title, content, source_type, created_at
                FROM project_context_documents
                WHERE project_id = :project_id
                  AND source_reference LIKE :session_prefix
                ORDER BY created_at, context_id
                """
            ).bindparams(bindparam("project_id", type_=UUID_BIND)),
            {
                "project_id": project_id,
                "session_prefix": f"ser://sessions/{session_id}/contexts/%",
            },
        ).mappings().all()
        run_rows = session.execute(
            text(
                """
                SELECT generation_run_id, model_name, model_version, prompt_version,
                       generation_parameters, status, error_message, created_at, completed_at
                FROM generation_runs
                WHERE session_id = :session_id
                ORDER BY created_at, generation_run_id
                """
            ).bindparams(bindparam("session_id", type_=UUID_BIND)),
            {"session_id": session_id},
        ).mappings().all()
        candidate_rows = session.execute(
            text(
                """
                SELECT candidate_id, generation_run_id, candidate_number, user_story,
                       candidate_rank, selected, candidate_status
                FROM story_candidates
                WHERE session_id = :session_id
                ORDER BY candidate_rank, candidate_id
                """
            ).bindparams(bindparam("session_id", type_=UUID_BIND)),
            {"session_id": session_id},
        ).mappings().all()
        criteria_rows = session.execute(
            text(
                """
                SELECT ac.criteria_id, ac.candidate_id, ac.category, ac.given_condition,
                       ac.when_condition, ac.then_result, ac.criterion_order
                FROM acceptance_criteria AS ac
                JOIN story_candidates AS sc ON sc.candidate_id = ac.candidate_id
                WHERE sc.session_id = :session_id
                ORDER BY sc.generation_run_id, ac.criterion_order, ac.criteria_id
                """
            ).bindparams(bindparam("session_id", type_=UUID_BIND)),
            {"session_id": session_id},
        ).mappings().all()
        warning_rows = session.execute(
            text(
                """
                SELECT aw.candidate_id, aw.warning_text
                FROM assumption_warnings AS aw
                JOIN story_candidates AS sc ON sc.candidate_id = aw.candidate_id
                WHERE sc.session_id = :session_id
                ORDER BY aw.warning_id
                """
            ).bindparams(bindparam("session_id", type_=UUID_BIND)),
            {"session_id": session_id},
        ).mappings().all()

        criteria_by_candidate: dict[UUID, list[SavedAcceptanceCriterion]] = {}
        for row in criteria_rows:
            criteria_by_candidate.setdefault(row["candidate_id"], []).append(
                SavedAcceptanceCriterion(
                    criteria_id=row["criteria_id"],
                    category=row["category"],
                    given=row["given_condition"],
                    when=row["when_condition"],
                    then=row["then_result"],
                    criterion_order=row["criterion_order"],
                )
            )
        warnings_by_candidate: dict[UUID, list[str]] = {}
        for row in warning_rows:
            warnings_by_candidate.setdefault(row["candidate_id"], []).append(row["warning_text"])

        candidates_by_run: dict[UUID, list[SavedStoryCandidate]] = {}
        for row in candidate_rows:
            candidates_by_run.setdefault(row["generation_run_id"], []).append(
                SavedStoryCandidate(
                    candidate_id=row["candidate_id"],
                    candidate_number=row["candidate_number"],
                    user_story=row["user_story"],
                    candidate_rank=row["candidate_rank"],
                    selected=row["selected"],
                    candidate_status=row["candidate_status"],
                    unsupported_assumptions=warnings_by_candidate.get(row["candidate_id"], []),
                    acceptance_criteria=criteria_by_candidate.get(row["candidate_id"], []),
                )
            )

        generations: list[SavedGenerationRun] = []
        for row in run_rows:
            parameters = row["generation_parameters"]
            if isinstance(parameters, str):
                parameters = json.loads(parameters)
            parameters = parameters if isinstance(parameters, dict) else {}
            focus_by_candidate = parameters.get("focus_by_candidate", {})
            candidates = candidates_by_run.get(row["generation_run_id"], [])
            for candidate in candidates:
                candidate.focus = str(
                    focus_by_candidate.get(str(candidate.candidate_number), parameters.get("focus", ""))
                )
            generations.append(
                SavedGenerationRun(
                    generation_run_id=row["generation_run_id"],
                    model_name=row["model_name"],
                    model_version=row["model_version"],
                    prompt_version=row["prompt_version"],
                    generation_parameters=parameters,
                    status=row["status"],
                    error_message=row["error_message"],
                    created_at=row["created_at"],
                    completed_at=row["completed_at"],
                    candidates=candidates,
                )
            )

        histories.append(
            SavedRefinementSession(
                session_id=session_id,
                project_context=session_row["project_context"],
                status=session_row["status"],
                created_at=session_row["created_at"],
                updated_at=session_row["updated_at"],
                contexts=[
                    SavedContextVersion(
                        context_id=row["context_id"],
                        title=row["title"],
                        content=row["content"],
                        source_type=row["source_type"],
                        created_at=row["created_at"],
                    )
                    for row in context_rows
                ],
                generations=generations,
            )
        )

    return RequirementHistoryResponse(
        requirement_id=requirement_id,
        project_id=project_id,
        sessions=histories,
    )


def generate_context(session: Session, request: GenerateContextRequest) -> GenerateContextResponse:
    requirement = _validated_requirement(
        session, request.requirement_id, request.project_id, request.requirement
    )
    for document in request.project_documents:
        if document.document_id is None:
            continue
        existing_document = session.execute(
            text(
                """
                SELECT title, content, source_reference
                FROM project_context_documents
                WHERE context_id = :context_id AND project_id = :project_id
                """
            ),
            {"context_id": document.document_id, "project_id": request.project_id},
        ).mappings().one_or_none()
        if existing_document is None:
            raise WorkflowNotFoundError("A supplied project document is not available in this project.")
        if (
            existing_document["title"] != document.title
            or existing_document["content"] != document.content
            or existing_document["source_reference"] != document.source_reference
        ):
            raise WorkflowConflictError("A supplied project document differs from its stored version.")

    session_id = uuid4()
    session.execute(
        text(
            """
            INSERT INTO refinement_sessions (
                session_id, requirement_id, created_by, status
            ) VALUES (:session_id, :requirement_id, :created_by, 'pending')
            """
        ),
        {
            "session_id": session_id,
            "requirement_id": request.requirement_id,
            "created_by": requirement.created_by,
        },
    )
    session.commit()
    run_id = _create_generation_run(
        session,
        session_id,
        "project_context_model",
        "project_context",
        {"document_count": len(request.project_documents)},
    )

    try:
        model_response = ai_service.generate_context(request)
        if model_response.requirement_id != str(request.requirement_id):
            raise AIModelOutputError("Context model returned a different requirement ID.")
        context_id = uuid4()
        session.execute(
            text(
                """
                INSERT INTO project_context_documents (
                    context_id, project_id, title, content, source_type,
                    source_reference, created_by
                ) VALUES (
                    :context_id, :project_id, 'SER generated project context', :content, 'other',
                    :source_reference, :created_by
                )
                """
            ),
            {
                "context_id": context_id,
                "project_id": request.project_id,
                "content": model_response.generated_context,
                "source_reference": f"ser://sessions/{session_id}/contexts/{context_id}",
                "created_by": requirement.created_by,
            },
        )
        _mark_generation_completed(session, run_id)
    except AIEngineError as exc:
        _mark_generation_failed(session, run_id, exc)
        raise
    except SQLAlchemyError:
        session.rollback()
        _mark_generation_failed(session, run_id, RuntimeError("Context persistence failed."))
        raise

    return GenerateContextResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=session_id,
        context_id=context_id,
        generated_context=model_response.generated_context,
        status="completed",
    )


def confirm_context(session: Session, request: ConfirmContextRequest) -> ConfirmContextResponse:
    session_row = _session_for_requirement(
        session, request.session_id, request.requirement_id, request.project_id
    )
    _context_version_content(
        session, request.session_id, request.context_id, request.project_id
    )
    requirement = session.get(Requirement, request.requirement_id)
    if requirement is None:
        raise WorkflowNotFoundError("Validated requirement not found.")

    confirmed_context_id = uuid4()
    session.execute(
        text(
            """
            INSERT INTO project_context_documents (
                context_id, project_id, title, content, source_type,
                source_reference, created_by
            ) VALUES (
                :context_id, :project_id, 'SER confirmed project context', :content, 'manual',
                :source_reference, :created_by
            )
            """
        ),
        {
            "context_id": confirmed_context_id,
            "project_id": request.project_id,
            "content": request.confirmed_context,
            "source_reference": f"ser://sessions/{request.session_id}/contexts/{confirmed_context_id}",
            "created_by": requirement.created_by,
        },
    )
    session.execute(
        text(
            """
            UPDATE refinement_sessions
            SET project_context = :project_context, status = 'processing',
                updated_at = CURRENT_TIMESTAMP
            WHERE session_id = :session_id
            """
        ),
        {"project_context": request.confirmed_context, "session_id": request.session_id},
    )
    if (session_row["project_context"] or "").strip() != request.confirmed_context.strip():
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET selected = false
                WHERE session_id = :session_id
                """
            ),
            {"session_id": request.session_id},
        )
    session.commit()
    return ConfirmContextResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        context_id=confirmed_context_id,
        confirmed_context=request.confirmed_context,
        status="confirmed",
    )


def generate_user_stories(
    session: Session,
    request: GenerateUserStoriesRequest,
) -> GenerateUserStoriesResponse:
    _validated_requirement(
        session, request.requirement_id, request.project_id, request.requirement
    )
    _session_for_requirement(session, request.session_id, request.requirement_id, request.project_id)
    _validate_context_version(
        session, request.session_id, request.context_id, request.project_id, request.confirmed_context
    )
    run_id = _create_generation_run(
        session,
        request.session_id,
        "flan_t5_user_story_model",
        "user_stories",
        {"candidate_count": 3, "context_id": str(request.context_id)},
    )

    try:
        model_response = ai_service.generate_user_stories(request)
        if model_response.requirement_id != str(request.requirement_id):
            raise AIModelOutputError("User-story model returned a different requirement ID.")
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET selected = false
                WHERE session_id = :session_id
                """
            ),
            {"session_id": request.session_id},
        )
        candidates: list[StoryCandidateOutput] = []
        focus_by_candidate: dict[str, str] = {}
        for item in model_response.candidates:
            candidate_id = uuid4()
            session.execute(
                text(
                    """
                    INSERT INTO story_candidates (
                        candidate_id, session_id, generation_run_id, candidate_number,
                        user_story, candidate_rank, selected, candidate_status
                    ) VALUES (
                        :candidate_id, :session_id, :run_id, :candidate_number,
                        :user_story, :candidate_rank, false, 'generated'
                    )
                    """
                ),
                {
                    "candidate_id": candidate_id,
                    "session_id": request.session_id,
                    "run_id": run_id,
                    "candidate_number": item.candidate_number,
                    "user_story": item.user_story,
                    "candidate_rank": item.candidate_number,
                },
            )
            _record_assumption_warnings(session, candidate_id, item.unsupported_assumptions)
            focus_by_candidate[str(item.candidate_number)] = item.focus
            candidates.append(
                StoryCandidateOutput(
                    candidate_id=candidate_id,
                    story_id=f"{request.requirement_id}-S{item.candidate_number}-{candidate_id.hex[:8]}",
                    **item.model_dump(),
                )
            )

        session.execute(
            text(
                """
                INSERT INTO context_retrievals (
                    retrieval_id, session_id, context_id, relevance_score, retrieval_method
                ) VALUES (
                    :retrieval_id, :session_id, :context_id, 1.0, 'confirmed_context'
                )
                ON CONFLICT DO NOTHING
                """
            ),
            {
                "retrieval_id": uuid4(),
                "session_id": request.session_id,
                "context_id": request.context_id,
            },
        )
        session.execute(
            text(
                """
                UPDATE refinement_sessions
                SET status = 'completed', updated_at = CURRENT_TIMESTAMP
                WHERE session_id = :session_id
                """
            ),
            {"session_id": request.session_id},
        )
        _mark_generation_completed(
            session,
            run_id,
            {
                "request_type": "user_stories",
                "candidate_count": 3,
                "context_id": str(request.context_id),
                "focus_by_candidate": focus_by_candidate,
            },
        )
    except AIEngineError as exc:
        _mark_generation_failed(session, run_id, exc)
        raise
    except SQLAlchemyError:
        session.rollback()
        _mark_generation_failed(session, run_id, RuntimeError("User-story persistence failed."))
        raise

    return GenerateUserStoriesResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        context_id=request.context_id,
        generation_run_id=run_id,
        candidates=candidates,
        status="completed",
    )


def select_story(session: Session, request: SelectStoryRequest) -> SelectStoryResponse:
    requirement = session.get(Requirement, request.requirement_id)
    if requirement is None:
        raise WorkflowNotFoundError("Validated requirement not found.")
    _validated_requirement(
        session,
        request.requirement_id,
        request.project_id,
        requirement.description,
    )
    _session_for_requirement(
        session,
        request.session_id,
        request.requirement_id,
        request.project_id,
    )
    _validate_context_version(
        session,
        request.session_id,
        request.context_id,
        request.project_id,
        request.confirmed_context,
    )
    candidate_row = session.execute(
        text(
            """
            SELECT candidate_number, candidate_rank, user_story
            FROM story_candidates
            WHERE candidate_id = :candidate_id AND session_id = :session_id
            """
        ),
        {
            "candidate_id": request.candidate_id,
            "session_id": request.session_id,
        },
    ).mappings().one_or_none()
    if candidate_row is None:
        raise WorkflowNotFoundError("Candidate not found in this refinement session.")

    selected_id = request.candidate_id
    story_id = f"{request.requirement_id}-S{candidate_row['candidate_number']}-{selected_id.hex[:8]}"
    if candidate_row["user_story"].strip() != request.selected_user_story.strip():
        selected_id = uuid4()
        generation_run_id = uuid4()
        parameters = {
            "request_type": "manual_story_edit",
            "source_candidate_id": str(request.candidate_id),
            "candidate_number": candidate_row["candidate_number"],
            "focus": request.focus,
            "unsupported_assumptions": request.unsupported_assumptions,
        }
        try:
            session.execute(
                text(
                    """
                    INSERT INTO generation_runs (
                        generation_run_id, session_id, model_name, model_version,
                        prompt_version, generation_parameters, status, completed_at
                    ) VALUES (
                        :run_id, :session_id, 'manual-story-edit', 'manual-v1',
                        'ser-v1', CAST(:parameters AS jsonb), 'completed', CURRENT_TIMESTAMP
                    )
                    """
                ),
                {
                    "run_id": generation_run_id,
                    "session_id": request.session_id,
                    "parameters": json.dumps(parameters),
                },
            )
            session.execute(
                text(
                    """
                    INSERT INTO story_candidates (
                        candidate_id, session_id, generation_run_id, candidate_number,
                        user_story, candidate_rank, selected, candidate_status
                    ) VALUES (
                        :candidate_id, :session_id, :run_id, :candidate_number,
                        :user_story, :candidate_rank, false, 'edited'
                    )
                    """
                ),
                {
                    "candidate_id": selected_id,
                    "session_id": request.session_id,
                    "run_id": generation_run_id,
                    "candidate_number": candidate_row["candidate_number"],
                    "user_story": request.selected_user_story,
                    "candidate_rank": candidate_row["candidate_rank"],
                },
            )
            _record_assumption_warnings(session, selected_id, request.unsupported_assumptions)
        except SQLAlchemyError:
            session.rollback()
            raise
        story_id = f"{request.requirement_id}-S{candidate_row['candidate_number']}-{selected_id.hex[:8]}"

    try:
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET selected = (candidate_id = :candidate_id)
                WHERE session_id = :session_id
                """
            ),
            {
                "candidate_id": selected_id,
                "session_id": request.session_id,
            },
        )
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        raise

    return SelectStoryResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        candidate_id=selected_id,
        story_id=story_id,
        candidate_number=candidate_row["candidate_number"],
        user_story=request.selected_user_story,
        focus=request.focus,
        unsupported_assumptions=request.unsupported_assumptions,
        selected=True,
    )


def generate_acceptance_criteria(
    session: Session,
    request: GenerateAcceptanceCriteriaRequest,
) -> GenerateAcceptanceCriteriaResponse:
    _validated_requirement(
        session, request.requirement_id, request.project_id, request.requirement
    )
    _session_for_requirement(session, request.session_id, request.requirement_id, request.project_id)
    _validate_context_version(
        session, request.session_id, request.context_id, request.project_id, request.confirmed_context
    )
    candidate_row = session.execute(
        text(
            """
            SELECT candidate_id, candidate_number, candidate_rank, user_story, selected
            FROM story_candidates
            WHERE candidate_id = :candidate_id AND session_id = :session_id
            """
        ),
        {"candidate_id": request.candidate_id, "session_id": request.session_id},
    ).mappings().one_or_none()
    if candidate_row is None:
        raise WorkflowNotFoundError("Selected candidate not found in this refinement session.")
    if not candidate_row["selected"]:
        raise WorkflowConflictError("Select and save a user-story candidate before generating criteria.")
    if candidate_row["user_story"].strip() != request.selected_user_story.strip():
        raise WorkflowConflictError("Save the edited user story before generating acceptance criteria.")

    run_id = _create_generation_run(
        session,
        request.session_id,
        "acceptance-criteria-qwen",
        "acceptance_criteria",
        {
            "selected_candidate_id": str(request.candidate_id),
            "context_id": str(request.context_id),
            "domain": request.domain,
        },
        model_version="pending-local-adapter",
    )
    try:
        model_request = request.model_copy(
            update={"selected_user_story": candidate_row["user_story"]}
        )
        model_response = ai_service.generate_acceptance_criteria(model_request)

        version_candidate_id = uuid4()
        _mark_previous_criteria_versions_outdated(
            session,
            request.session_id,
            request.candidate_id,
        )
        session.execute(
            text(
                """
                INSERT INTO story_candidates (
                    candidate_id, session_id, generation_run_id, candidate_number,
                    user_story, candidate_rank, selected, candidate_status
                ) VALUES (
                    :candidate_id, :session_id, :run_id, :candidate_number,
                    :user_story, :candidate_rank, false, 'generated'
                )
                """
            ),
            {
                "candidate_id": version_candidate_id,
                "session_id": request.session_id,
                "run_id": run_id,
                "candidate_number": candidate_row["candidate_number"],
                "user_story": request.selected_user_story,
                "candidate_rank": candidate_row["candidate_rank"],
            },
        )

        for index, criterion in enumerate(model_response.acceptance_criteria, start=1):
            session.execute(
                text(
                    """
                    INSERT INTO acceptance_criteria (
                        criteria_id, candidate_id, category, given_condition,
                        when_condition, then_result, criterion_order
                    ) VALUES (
                        :criteria_id, :candidate_id, :category, :given, :when, :then, :criterion_order
                    )
                    """
                ),
                {
                    "criteria_id": uuid4(),
                    "candidate_id": version_candidate_id,
                    "category": criterion.category,
                    "given": criterion.given,
                    "when": criterion.when,
                    "then": criterion.then,
                    "criterion_order": index,
                },
            )
            _record_assumption_warnings(
                session, version_candidate_id, criterion.unsupported_assumptions
            )

        session.execute(
            text(
                """
                INSERT INTO context_retrievals (
                    retrieval_id, session_id, context_id, relevance_score, retrieval_method
                ) VALUES (
                    :retrieval_id, :session_id, :context_id, 1.0, 'confirmed_context'
                )
                ON CONFLICT DO NOTHING
                """
            ),
            {
                "retrieval_id": uuid4(),
                "session_id": request.session_id,
                "context_id": request.context_id,
            },
        )
        session.execute(
            text(
                """
                UPDATE refinement_sessions
                SET status = 'completed', updated_at = CURRENT_TIMESTAMP
                WHERE session_id = :session_id
                """
            ),
            {"session_id": request.session_id},
        )
        _mark_generation_completed(
            session,
            run_id,
            {
                "request_type": "acceptance_criteria",
                "selected_candidate_id": str(request.candidate_id),
                "criteria_version_candidate_id": str(version_candidate_id),
                "context_id": str(request.context_id),
                "selected_user_story": request.selected_user_story,
                "criteria_labels": [
                    item.criteria_id for item in model_response.acceptance_criteria
                ],
                "validation_warnings": model_response.validation_warnings,
            },
            model_version=model_response.model_version,
        )
    except AIEngineError as exc:
        _mark_generation_failed(session, run_id, exc)
        raise
    except SQLAlchemyError:
        session.rollback()
        _mark_generation_failed(session, run_id, RuntimeError("Acceptance-criteria persistence failed."))
        raise

    return GenerateAcceptanceCriteriaResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        candidate_id=request.candidate_id,
        criteria_version_id=version_candidate_id,
        generation_run_id=run_id,
        acceptance_criteria=model_response.acceptance_criteria,
        validation_warnings=model_response.validation_warnings,
        status="completed",
    )


def approve_acceptance_criteria(
    session: Session,
    request: ApproveAcceptanceCriteriaRequest,
) -> ApproveAcceptanceCriteriaResponse:
    _session_for_requirement(
        session,
        request.session_id,
        request.requirement_id,
        request.project_id,
    )
    requirement = session.get(Requirement, request.requirement_id)
    if (
        requirement is None
        or requirement.project_id != request.project_id
        or requirement.validation_status != "validated"
    ):
        raise WorkflowNotFoundError("Validated requirement not found.")

    version = session.execute(
        text(
            """
            SELECT sc.candidate_id, sc.generation_run_id, sc.candidate_status,
                   COUNT(DISTINCT ac.category) AS category_count
            FROM story_candidates AS sc
            LEFT JOIN acceptance_criteria AS ac ON ac.candidate_id = sc.candidate_id
            WHERE sc.candidate_id = :criteria_version_id
              AND sc.session_id = :session_id
            GROUP BY sc.candidate_id, sc.generation_run_id, sc.candidate_status
            """
        ).bindparams(bindparam("session_id", type_=UUID_BIND)),
        {
            "criteria_version_id": request.criteria_version_id,
            "session_id": request.session_id,
        },
    ).mappings().one_or_none()
    if version is None:
        raise WorkflowNotFoundError("Acceptance-criteria version not found in this session.")
    if version["candidate_status"] in {"outdated", "approved_outdated"}:
        raise WorkflowConflictError("An outdated criteria version cannot be approved.")
    if version["category_count"] != 5:
        raise WorkflowConflictError("All five acceptance-criteria categories are required for approval.")

    approved_at = datetime.now(UTC).isoformat()
    approval = json.dumps({
        "status": "approved",
        "reviewer": request.reviewer,
        "notes": request.notes,
        "approved_at": approved_at,
    })
    try:
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET candidate_status = 'approved'
                WHERE candidate_id = :criteria_version_id
                """
            ),
            {"criteria_version_id": request.criteria_version_id},
        )
        session.execute(
            text(
                """
                UPDATE generation_runs
                SET generation_parameters = jsonb_set(
                    generation_parameters, '{approval}', CAST(:approval AS jsonb), true
                )
                WHERE generation_run_id = :generation_run_id
                """
            ),
            {
                "approval": approval,
                "generation_run_id": version["generation_run_id"],
            },
        )
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        raise

    return ApproveAcceptanceCriteriaResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        criteria_version_id=request.criteria_version_id,
        generation_run_id=version["generation_run_id"],
        reviewer=request.reviewer,
        status="approved",
    )


def save_acceptance_criteria_edits(
    session: Session,
    request: SaveAcceptanceCriteriaEditsRequest,
) -> GenerateAcceptanceCriteriaResponse:
    _validated_requirement(
        session, request.requirement_id, request.project_id, request.requirement
    )
    _session_for_requirement(session, request.session_id, request.requirement_id, request.project_id)
    _validate_context_version(
        session, request.session_id, request.context_id, request.project_id, request.confirmed_context
    )
    candidate_row = session.execute(
        text(
            """
            SELECT candidate_number, candidate_rank, user_story, selected
            FROM story_candidates
            WHERE candidate_id = :candidate_id AND session_id = :session_id
            """
        ),
        {"candidate_id": request.candidate_id, "session_id": request.session_id},
    ).mappings().one_or_none()
    if candidate_row is None:
        raise WorkflowNotFoundError("Selected candidate not found in this refinement session.")
    if not candidate_row["selected"]:
        raise WorkflowConflictError("Select and save a user-story candidate before saving criteria.")
    if candidate_row["user_story"].strip() != request.selected_user_story.strip():
        raise WorkflowConflictError("The edited user story differs from the selected candidate.")

    run_id = _create_generation_run(
        session,
        request.session_id,
        "manual-acceptance-criteria-edit",
        "acceptance_criteria_edit",
        {
            "selected_candidate_id": str(request.candidate_id),
            "context_id": str(request.context_id),
        },
    )
    version_candidate_id = uuid4()
    try:
        _mark_previous_criteria_versions_outdated(
            session,
            request.session_id,
            request.candidate_id,
        )
        session.execute(
            text(
                """
                INSERT INTO story_candidates (
                    candidate_id, session_id, generation_run_id, candidate_number,
                    user_story, candidate_rank, selected, candidate_status
                ) VALUES (
                    :candidate_id, :session_id, :run_id, :candidate_number,
                    :user_story, :candidate_rank, false, 'edited'
                )
                """
            ),
            {
                "candidate_id": version_candidate_id,
                "session_id": request.session_id,
                "run_id": run_id,
                "candidate_number": candidate_row["candidate_number"],
                "user_story": request.selected_user_story,
                "candidate_rank": candidate_row["candidate_rank"],
            },
        )
        for index, criterion in enumerate(request.acceptance_criteria, start=1):
            session.execute(
                text(
                    """
                    INSERT INTO acceptance_criteria (
                        criteria_id, candidate_id, category, given_condition,
                        when_condition, then_result, criterion_order
                    ) VALUES (
                        :criteria_id, :candidate_id, :category, :given, :when, :then, :criterion_order
                    )
                    """
                ),
                {
                    "criteria_id": uuid4(),
                    "candidate_id": version_candidate_id,
                    "category": criterion.category,
                    "given": criterion.given,
                    "when": criterion.when,
                    "then": criterion.then,
                    "criterion_order": index,
                },
            )
            _record_assumption_warnings(
                session, version_candidate_id, criterion.unsupported_assumptions
            )
        _mark_generation_completed(
            session,
            run_id,
            {
                "request_type": "acceptance_criteria_edit",
                "selected_candidate_id": str(request.candidate_id),
                "criteria_version_candidate_id": str(version_candidate_id),
                "context_id": str(request.context_id),
                "selected_user_story": request.selected_user_story,
                "criteria_labels": [item.criteria_id for item in request.acceptance_criteria],
            },
        )
    except SQLAlchemyError:
        session.rollback()
        _mark_generation_failed(session, run_id, RuntimeError("Acceptance-criteria edit persistence failed."))
        raise

    return GenerateAcceptanceCriteriaResponse(
        requirement_id=request.requirement_id,
        project_id=request.project_id,
        session_id=request.session_id,
        candidate_id=request.candidate_id,
        criteria_version_id=version_candidate_id,
        generation_run_id=run_id,
        acceptance_criteria=request.acceptance_criteria,
        status="completed",
    )
