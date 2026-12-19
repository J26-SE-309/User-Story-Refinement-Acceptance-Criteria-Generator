"""Persistence and orchestration for the versioned SER AI workflow."""

import json
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai_schemas import (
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
    SaveAcceptanceCriteriaEditsRequest,
    StoryCandidateOutput,
)
from app.models import Requirement
from app.services import ai_service
from app.services.ai_service import AIEngineError, AIModelOutputError


class WorkflowNotFoundError(LookupError):
    """A requirement, session, context, or candidate does not exist in this project."""


class WorkflowConflictError(ValueError):
    """The requirement or confirmed context does not match the stored version."""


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
            "model_version": "local-finetune",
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
) -> None:
    if parameters is None:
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
                    generation_parameters = CAST(:parameters AS jsonb)
                WHERE generation_run_id = :run_id
                """
            ),
            {"run_id": run_id, "parameters": json.dumps(parameters)},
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
    _session_for_requirement(session, request.session_id, request.requirement_id, request.project_id)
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
            SELECT candidate_id, candidate_number, candidate_rank
            FROM story_candidates
            WHERE candidate_id = :candidate_id AND session_id = :session_id
            """
        ),
        {"candidate_id": request.candidate_id, "session_id": request.session_id},
    ).mappings().one_or_none()
    if candidate_row is None:
        raise WorkflowNotFoundError("Selected candidate not found in this refinement session.")

    run_id = _create_generation_run(
        session,
        request.session_id,
        "acceptance-criteria-model",
        "acceptance_criteria",
        {
            "selected_candidate_id": str(request.candidate_id),
            "context_id": str(request.context_id),
        },
    )
    try:
        model_response = ai_service.generate_acceptance_criteria(request)

        version_candidate_id = uuid4()
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET selected = (candidate_id = :candidate_id)
                WHERE generation_run_id = (
                    SELECT generation_run_id FROM story_candidates WHERE candidate_id = :candidate_id
                )
                """
            ),
            {"candidate_id": request.candidate_id},
        )
        session.execute(
            text(
                """
                INSERT INTO story_candidates (
                    candidate_id, session_id, generation_run_id, candidate_number,
                    user_story, candidate_rank, selected, candidate_status
                ) VALUES (
                    :candidate_id, :session_id, :run_id, :candidate_number,
                    :user_story, :candidate_rank, true, 'generated'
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
            },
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
        status="completed",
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
            SELECT candidate_number, candidate_rank
            FROM story_candidates
            WHERE candidate_id = :candidate_id AND session_id = :session_id
            """
        ),
        {"candidate_id": request.candidate_id, "session_id": request.session_id},
    ).mappings().one_or_none()
    if candidate_row is None:
        raise WorkflowNotFoundError("Selected candidate not found in this refinement session.")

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
        session.execute(
            text(
                """
                UPDATE story_candidates
                SET selected = (candidate_id = :candidate_id)
                WHERE generation_run_id = (
                    SELECT generation_run_id FROM story_candidates WHERE candidate_id = :candidate_id
                )
                """
            ),
            {"candidate_id": request.candidate_id},
        )
        session.execute(
            text(
                """
                INSERT INTO story_candidates (
                    candidate_id, session_id, generation_run_id, candidate_number,
                    user_story, candidate_rank, selected, candidate_status
                ) VALUES (
                    :candidate_id, :session_id, :run_id, :candidate_number,
                    :user_story, :candidate_rank, true, 'edited'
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
