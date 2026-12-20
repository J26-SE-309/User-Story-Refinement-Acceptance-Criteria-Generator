from datetime import datetime
from types import SimpleNamespace
from uuid import UUID

import pytest

from app import db
from app.ai_schemas import (
    AcceptanceCriterionOutput,
    ApproveAcceptanceCriteriaRequest,
    GenerateAcceptanceCriteriaRequest,
    SelectStoryRequest,
)
from app.services import ai_workflow
from app.services.ai_workflow import (
    WorkflowConflictError,
    approve_acceptance_criteria,
    generate_acceptance_criteria,
    select_story,
)

REQ = UUID("00000000-0000-0000-0000-000000000011")
PROJECT = UUID("00000000-0000-0000-0000-000000000001")
SESSION = UUID("00000000-0000-0000-0000-000000000021")
CONTEXT = UUID("00000000-0000-0000-0000-000000000031")
RUN = UUID("00000000-0000-0000-0000-000000000041")
CANDIDATE = UUID("00000000-0000-0000-0000-000000000051")
CRITERION = UUID("00000000-0000-0000-0000-000000000061")
CREATED = datetime(2026, 1, 1, 10, 0)


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def mappings(self):
        return self

    def all(self):
        return self.rows

    def one_or_none(self):
        return self.rows[0] if self.rows else None


class FakeSession:
    def get(self, _model, _key):
        return SimpleNamespace(
            project_id=PROJECT,
            description="A learner can book a tutor.",
            validation_status="validated",
        )

    def execute(self, statement, _parameters):
        query = str(statement)
        if "FROM refinement_sessions" in query:
            rows = [{
                "session_id": SESSION,
                "project_context": "Confirmed tutoring rules.",
                "status": "completed",
                "created_at": CREATED,
                "updated_at": CREATED,
            }]
        elif "FROM project_context_documents" in query:
            rows = [{
                "context_id": CONTEXT,
                "title": "Confirmed context",
                "content": "Slots can only be booked once.",
                "source_type": "manual",
                "created_at": CREATED,
            }]
        elif "FROM generation_runs" in query:
            rows = [{
                "generation_run_id": RUN,
                "model_name": "flan_t5_user_story_model",
                "model_version": "local-finetune",
                "prompt_version": "ser-v1",
                "generation_parameters": {
                    "request_type": "user_stories",
                    "focus_by_candidate": {"1": "booking"},
                },
                "status": "completed",
                "error_message": None,
                "created_at": CREATED,
                "completed_at": CREATED,
            }]
        elif "FROM story_candidates" in query:
            rows = [{
                "candidate_id": CANDIDATE,
                "generation_run_id": RUN,
                "candidate_number": 1,
                "user_story": "As a learner, I want to book a slot.",
                "candidate_rank": 1,
                "selected": True,
                "candidate_status": "generated",
            }]
        elif "FROM acceptance_criteria AS ac" in query:
            rows = [{
                "criteria_id": CRITERION,
                "candidate_id": CANDIDATE,
                "category": "happy_path",
                "given_condition": "An open slot exists.",
                "when_condition": "The learner books it.",
                "then_result": "The slot is reserved.",
                "criterion_order": 1,
            }]
        elif "FROM assumption_warnings AS aw" in query:
            rows = [{"candidate_id": CANDIDATE, "warning_text": "Confirm the tutor time zone."}]
        else:
            raise AssertionError(f"Unexpected history query: {query}")
        return FakeResult(rows)


def test_requirement_history_returns_saved_context_candidates_and_criteria(client):
    client.app.dependency_overrides[db.get_session] = FakeSession

    response = client.get(
        f"/api/v1/ai/requirements/{REQ}/history",
        params={"project_id": str(PROJECT)},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["requirement_id"] == str(REQ)
    saved_session = body["sessions"][0]
    assert saved_session["project_context"] == "Confirmed tutoring rules."
    assert saved_session["contexts"][0]["context_id"] == str(CONTEXT)
    saved_run = saved_session["generations"][0]
    assert saved_run["model_name"] == "flan_t5_user_story_model"
    assert saved_run["candidates"][0]["focus"] == "booking"
    assert saved_run["candidates"][0]["unsupported_assumptions"] == ["Confirm the tutor time zone."]
    assert saved_run["candidates"][0]["acceptance_criteria"][0]["then"] == "The slot is reserved."


def test_requirement_history_is_project_scoped(client):
    response = client.get(
        f"/api/v1/ai/requirements/{REQ}/history",
        params={"project_id": "00000000-0000-0000-0000-000000000099"},
    )

    assert response.status_code == 404


def test_selecting_an_edited_story_saves_a_new_candidate_version():
    class SelectionSession:
        def __init__(self):
            self.statements = []

        def get(self, _model, _key):
            return SimpleNamespace(
                project_id=PROJECT,
                description="A learner can book a tutor.",
                validation_status="validated",
                created_by=None,
            )

        def execute(self, statement, _parameters):
            query = str(statement)
            self.statements.append(query)
            if "FROM refinement_sessions AS rs" in query:
                rows = [{
                    "session_id": SESSION,
                    "project_context": "Confirmed context",
                    "project_id": PROJECT,
                    "created_by": None,
                    "description": "A learner can book a tutor.",
                }]
            elif "SELECT content" in query:
                rows = [{"content": "Confirmed context"}]
            elif "SELECT candidate_number" in query:
                rows = [{
                    "candidate_number": 2,
                    "candidate_rank": 2,
                    "user_story": "Original story.",
                }]
            else:
                rows = []
            return FakeResult(rows)

        def commit(self):
            pass

        def rollback(self):
            pass

    session = SelectionSession()
    response = select_story(
        session,
        SelectStoryRequest(
            requirement_id=REQ,
            project_id=PROJECT,
            session_id=SESSION,
            context_id=CONTEXT,
            candidate_id=CANDIDATE,
            confirmed_context="Confirmed context",
            selected_user_story="Edited story.",
            focus="booking",
        ),
    )

    assert response.selected is True
    assert response.user_story == "Edited story."
    assert response.candidate_id != CANDIDATE
    assert any("manual-story-edit" in statement for statement in session.statements)
    assert any("UPDATE story_candidates" in statement for statement in session.statements)


def test_acceptance_criteria_generation_requires_a_persisted_selection():
    class UnselectedSession:
        def get(self, _model, _key):
            return SimpleNamespace(
                project_id=PROJECT,
                description="A learner can book a tutor.",
                validation_status="validated",
            )

        def execute(self, statement, _parameters):
            query = str(statement)
            if "FROM refinement_sessions AS rs" in query:
                rows = [{"session_id": SESSION}]
            elif "SELECT content" in query:
                rows = [{"content": "Confirmed context"}]
            elif "FROM story_candidates" in query:
                rows = [{
                    "candidate_id": CANDIDATE,
                    "candidate_number": 2,
                    "candidate_rank": 2,
                    "user_story": "Persisted selected story.",
                    "selected": False,
                }]
            else:
                raise AssertionError(f"Unexpected query: {query}")
            return FakeResult(rows)

    with pytest.raises(WorkflowConflictError, match="Select and save"):
        generate_acceptance_criteria(
            UnselectedSession(),
            GenerateAcceptanceCriteriaRequest(
                requirement_id=REQ,
                project_id=PROJECT,
                session_id=SESSION,
                context_id=CONTEXT,
                candidate_id=CANDIDATE,
                requirement="A learner can book a tutor.",
                confirmed_context="Confirmed context",
                selected_user_story="Persisted selected story.",
            ),
        )


def test_criteria_generation_uses_the_persisted_selected_story_and_records_model_version(monkeypatch):
    class GenerationSession:
            def __init__(self):
                self.statements = []
                self.commit_count = 0

            def get(self, _model, _key):
                return SimpleNamespace(
                    project_id=PROJECT,
                    description="A learner can book a tutor.",
                    validation_status="validated",
                    created_by=None,
                )

            def execute(self, statement, parameters):
                query = str(statement)
                self.statements.append((query, parameters))
                if "FROM refinement_sessions AS rs" in query:
                    rows = [{
                        "session_id": SESSION,
                        "project_context": "Confirmed context",
                        "project_id": PROJECT,
                        "created_by": None,
                        "description": "A learner can book a tutor.",
                    }]
                elif "SELECT content" in query:
                    rows = [{"content": "Confirmed context"}]
                elif "SELECT candidate_id, candidate_number, candidate_rank, user_story" in query:
                    rows = [{
                        "candidate_id": CANDIDATE,
                        "candidate_number": 2,
                        "candidate_rank": 2,
                        "user_story": "Persisted selected story.",
                        "selected": True,
                    }]
                else:
                    rows = []
                return FakeResult(rows)

            def commit(self):
                self.commit_count += 1

            def rollback(self):
                pass

    captured = {}
    criteria = [
            AcceptanceCriterionOutput(
                criteria_id=f"AC{index}",
                category=category,
                given="A member has submitted a valid request.",
                when="The member submits the request.",
                then="The system evaluates that request.",
            )
            for index, category in enumerate(
                (
                    "happy_path",
                    "negative",
                    "edge_case",
                    "security_concurrency_error",
                    "failure_exception_handling",
                ),
                start=1,
            )
    ]

    def generate(model_request):
            captured["request"] = model_request
            return SimpleNamespace(
                acceptance_criteria=criteria,
                model_version="sha256:adapter-version",
                validation_warnings=["Review the security policy."],
            )

    monkeypatch.setattr(ai_workflow.ai_service, "generate_acceptance_criteria", generate)
    session = GenerationSession()
    response = generate_acceptance_criteria(
            session,
            GenerateAcceptanceCriteriaRequest(
                requirement_id=REQ,
                project_id=PROJECT,
                session_id=SESSION,
                context_id=CONTEXT,
                candidate_id=CANDIDATE,
                requirement="A learner can book a tutor.",
                confirmed_context="Confirmed context",
                selected_user_story="Persisted selected story. ",
            ),
    )

    assert captured["request"].selected_user_story == "Persisted selected story."
    assert response.validation_warnings == ["Review the security policy."]
    assert any(
            "UPDATE generation_runs" in query
            and parameters["model_version"] == "sha256:adapter-version"
            for query, parameters in session.statements
    )
    assert any("INSERT INTO acceptance_criteria" in query for query, _ in session.statements)
    assert any(
        "selected, candidate_status" in query and ":candidate_rank, false, 'generated'" in query
        for query, _ in session.statements
    )
    assert not any(
        "SET selected = (candidate_id = :candidate_id)" in query
        for query, _ in session.statements
    )
    assert session.commit_count == 2


def test_approval_is_saved_to_the_current_five_category_version():
    class ApprovalSession:
        def __init__(self):
            self.statements = []
            self.commit_count = 0

        def get(self, _model, _key):
            return SimpleNamespace(
                project_id=PROJECT,
                validation_status="validated",
            )

        def execute(self, statement, parameters):
            query = str(statement)
            self.statements.append((query, parameters))
            if "FROM refinement_sessions AS rs" in query:
                rows = [{"session_id": SESSION}]
            elif "COUNT(DISTINCT ac.category)" in query:
                rows = [{
                    "candidate_id": CANDIDATE,
                    "generation_run_id": RUN,
                    "candidate_status": "generated",
                    "category_count": 5,
                }]
            else:
                rows = []
            return FakeResult(rows)

        def commit(self):
            self.commit_count += 1

        def rollback(self):
            pass

    session = ApprovalSession()
    result = approve_acceptance_criteria(
        session,
        ApproveAcceptanceCriteriaRequest(
            requirement_id=REQ,
            project_id=PROJECT,
            session_id=SESSION,
            criteria_version_id=CANDIDATE,
            reviewer="Acceptance reviewer",
            notes="All five categories reviewed.",
        ),
    )

    assert result.status == "approved"
    assert result.reviewer == "Acceptance reviewer"
    assert any("jsonb_set" in query for query, _ in session.statements)
    assert any(
        "candidate_status = 'approved'" in query
        for query, _ in session.statements
    )
    assert session.commit_count == 1
