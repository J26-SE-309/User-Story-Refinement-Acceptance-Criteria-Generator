from uuid import UUID

from app.models import Requirement

PROJECT_ID = "00000000-0000-0000-0000-000000000001"
DRAFT_ID = UUID("00000000-0000-0000-0000-000000000021")


def test_requirements_list_uses_existing_schema_and_filters_by_project(client, test_session_factory):
    with test_session_factory() as session:
        session.add_all(
            [
                Requirement(
                    project_id=UUID(PROJECT_ID),
                    title="Draft requirement",
                    description="A learner can export results.",
                    validation_status="draft",
                ),
                Requirement(
                    requirement_id=UUID("00000000-0000-0000-0000-000000000022"),
                    project_id=UUID(PROJECT_ID),
                    title="Validated requirement",
                    description="A learner can search tutors.",
                    validation_status="validated",
                ),
            ]
        )
        session.commit()

    response = client.get("/api/v1/requirements", params={"project_id": PROJECT_ID})

    assert response.status_code == 200
    records = response.json()
    assert len(records) == 7
    assert {record["validation_status"] for record in records} == {"draft", "validated"}
    assert set(records[0]) == {
        "requirement_id",
        "project_id",
        "title",
        "description",
        "priority",
        "validation_status",
        "created_at",
        "updated_at",
    }

    validated = client.get("/api/v1/requirements", params={"validation_status": "validated"})
    assert validated.status_code == 200
    assert all(record["validation_status"] == "validated" for record in validated.json())


def test_requirement_create_update_validate_and_retrieve(client, test_session_factory):
    created = client.post(
        "/api/v1/requirements",
        json={
            "project_id": PROJECT_ID,
            "title": "New requirement",
            "description": "A learner can review their tutoring sessions.",
            "priority": "high",
        },
    )
    assert created.status_code == 201
    requirement = created.json()
    assert requirement["validation_status"] == "draft"

    requirement_id = requirement["requirement_id"]
    updated = client.patch(
        f"/api/v1/requirements/{requirement_id}",
        json={"title": "Review upcoming sessions", "priority": "critical"},
    )
    assert updated.status_code == 200
    assert updated.json()["title"] == "Review upcoming sessions"
    assert updated.json()["priority"] == "critical"

    validated = client.patch(
        f"/api/v1/requirements/{requirement_id}/validation",
        json={"validation_status": "validated"},
    )
    assert validated.status_code == 200
    assert validated.json()["validation_status"] == "validated"
    assert client.get(f"/api/v1/requirements/{requirement_id}").json()["description"] == (
        "A learner can review their tutoring sessions."
    )
    assert client.patch(
        f"/api/v1/requirements/{requirement_id}",
        json={"title": "Cannot update approved requirement"},
    ).status_code == 409


def test_requirement_create_rejects_unknown_project_and_status_transitions(client):
    missing_project = client.post(
        "/api/v1/requirements",
        json={
            "project_id": "00000000-0000-0000-0000-000000000099",
            "title": "New requirement",
            "description": "A learner can book a tutor.",
        },
    )
    assert missing_project.status_code == 404

    assert client.patch(
        f"/api/v1/requirements/{DRAFT_ID}/validation",
        json={"validation_status": "rejected"},
    ).status_code == 200
    assert client.patch(
        f"/api/v1/requirements/{DRAFT_ID}/validation",
        json={"validation_status": "validated"},
    ).status_code == 409


def test_requirement_detail_returns_404_for_missing_records(client):
    assert client.get("/api/v1/requirements/00000000-0000-0000-0000-000000000098").status_code == 404
    assert client.get("/api/v1/requirements/not-a-uuid").status_code == 422


def test_refine_requires_validated_requirement(client):
    response = client.post(
        "/api/v1/refine",
        json={"requirement_id": "00000000-0000-0000-0000-000000000099"},
    )

    assert response.status_code == 404
