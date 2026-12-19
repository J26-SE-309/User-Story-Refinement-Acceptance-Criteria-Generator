"""Seed one linked demo workflow across every existing Synapse database table."""

import argparse
import json
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import text

from app.db import engine

DEMO_IDS = {
    name: uuid5(NAMESPACE_URL, f"synapse-demo-data:{name}")
    for name in (
        "user",
        "project",
        "requirement",
        "context",
        "session",
        "generation",
        "candidate",
        "criterion_one",
        "criterion_two",
        "quality",
        "warning",
        "retrieval",
        "review",
        "revision",
        "approved_story",
        "approved_criterion_one",
        "approved_criterion_two",
    )
}

SAMPLE_CRITERIA = [
    {
        "category": "happy_path",
        "given_condition": "A tutor has an available time slot.",
        "when_condition": "A student books that time slot.",
        "then_result": "The system creates a confirmed tutoring session.",
    },
    {
        "category": "edge_case",
        "given_condition": "A tutor's time slot has already been booked.",
        "when_condition": "Another student attempts to book it.",
        "then_result": "The system rejects the booking and keeps the existing session.",
    },
]


def _insert_demo_rows(connection) -> dict[str, int]:
    user_id = DEMO_IDS["user"]
    project_id = DEMO_IDS["project"]
    requirement_id = DEMO_IDS["requirement"]
    context_id = DEMO_IDS["context"]
    session_id = DEMO_IDS["session"]
    generation_id = DEMO_IDS["generation"]
    candidate_id = DEMO_IDS["candidate"]
    approved_story_id = DEMO_IDS["approved_story"]

    rows = [
        (
            "app_users",
            """
            INSERT INTO app_users (user_id, full_name, email, role)
            VALUES (:user_id, 'Synapse Demo Reviewer', 'synapse-demo-reviewer@example.test', 'reviewer')
            ON CONFLICT DO NOTHING
            """,
            {"user_id": user_id},
        ),
        (
            "projects",
            """
            INSERT INTO projects (project_id, project_name, description, created_by)
            VALUES (:project_id, 'Synapse Tutoring Demo', 'Demo project seeded for local development.', :user_id)
            ON CONFLICT DO NOTHING
            """,
            {"project_id": project_id, "user_id": user_id},
        ),
        (
            "project_members",
            """
            INSERT INTO project_members (project_id, user_id, member_role)
            VALUES (:project_id, :user_id, 'reviewer')
            ON CONFLICT DO NOTHING
            """,
            {"project_id": project_id, "user_id": user_id},
        ),
        (
            "requirements",
            """
            INSERT INTO requirements
                (requirement_id, project_id, title, description, priority, validation_status, created_by)
            VALUES
                (:requirement_id, :project_id, 'Demo: Book a tutoring session',
                 'A student can book an available tutoring session by selecting a tutor, date, and time.',
                 'high', 'validated', :user_id)
            ON CONFLICT DO NOTHING
            """,
            {"requirement_id": requirement_id, "project_id": project_id, "user_id": user_id},
        ),
        (
            "project_context_documents",
            """
            INSERT INTO project_context_documents
                (context_id, project_id, title, content, source_type, source_reference, created_by)
            VALUES
                (:context_id, :project_id, 'Demo booking policy',
                 'A tutoring slot can be booked by at most one student.',
                 'manual', 'demo://booking-policy', :user_id)
            ON CONFLICT DO NOTHING
            """,
            {"context_id": context_id, "project_id": project_id, "user_id": user_id},
        ),
        (
            "refinement_sessions",
            """
            INSERT INTO refinement_sessions
                (session_id, requirement_id, created_by, project_context, status)
            VALUES
                (:session_id, :requirement_id, :user_id,
                 'Tutoring slots are exclusive; a booked slot is no longer available.', 'completed')
            ON CONFLICT DO NOTHING
            """,
            {"session_id": session_id, "requirement_id": requirement_id, "user_id": user_id},
        ),
        (
            "generation_runs",
            """
            INSERT INTO generation_runs
                (generation_run_id, session_id, model_name, model_version, prompt_version,
                 generation_parameters, status, completed_at)
            VALUES
                (:generation_id, :session_id, 'synapse-demo', 'demo-v1', 'demo-prompt-v1',
                 CAST(:parameters AS jsonb), 'completed', CURRENT_TIMESTAMP)
            ON CONFLICT DO NOTHING
            """,
            {
                "generation_id": generation_id,
                "session_id": session_id,
                "parameters": json.dumps({"candidate_count": 1, "seeded_sample": True}),
            },
        ),
        (
            "story_candidates",
            """
            INSERT INTO story_candidates
                (candidate_id, session_id, generation_run_id, candidate_number, user_story,
                 candidate_rank, selected, candidate_status)
            VALUES
                (:candidate_id, :session_id, :generation_id, 1,
                 'As a student, I want to book an available tutoring slot, so that I can receive tutoring.',
                 1, TRUE, 'approved')
            ON CONFLICT DO NOTHING
            """,
            {"candidate_id": candidate_id, "session_id": session_id, "generation_id": generation_id},
        ),
        (
            "acceptance_criteria",
            """
            INSERT INTO acceptance_criteria
                (criteria_id, candidate_id, category, given_condition, when_condition, then_result, criterion_order)
            VALUES
                (:criteria_id, :candidate_id, :category, :given_condition, :when_condition, :then_result, :position)
            ON CONFLICT DO NOTHING
            """,
            {
                "criteria_id": DEMO_IDS["criterion_one"],
                "candidate_id": candidate_id,
                **SAMPLE_CRITERIA[0],
                "position": 1,
            },
        ),
        (
            "acceptance_criteria",
            """
            INSERT INTO acceptance_criteria
                (criteria_id, candidate_id, category, given_condition, when_condition, then_result, criterion_order)
            VALUES
                (:criteria_id, :candidate_id, :category, :given_condition, :when_condition, :then_result, :position)
            ON CONFLICT DO NOTHING
            """,
            {
                "criteria_id": DEMO_IDS["criterion_two"],
                "candidate_id": candidate_id,
                **SAMPLE_CRITERIA[1],
                "position": 2,
            },
        ),
        (
            "quality_scores",
            """
            INSERT INTO quality_scores
                (score_id, candidate_id, completeness, clarity, testability, invest_score,
                 requirement_relevance, context_relevance, criteria_coverage, consistency,
                 final_score, scoring_method_version)
            VALUES
                (:score_id, :candidate_id, 96, 93, 92, 95, 94, 88, 90, 97, 93, 'demo-v1')
            ON CONFLICT DO NOTHING
            """,
            {"score_id": DEMO_IDS["quality"], "candidate_id": candidate_id},
        ),
        (
            "assumption_warnings",
            """
            INSERT INTO assumption_warnings
                (warning_id, candidate_id, warning_text, warning_type, severity, evidence_text,
                 source_type, resolution_status)
            VALUES
                (:warning_id, :candidate_id,
                 'Confirm the tutor time zone before exposing available slots.',
                 'unsupported_assumption', 'low',
                 'The requirement does not specify how time zones are displayed.',
                 'requirement', 'unresolved')
            ON CONFLICT DO NOTHING
            """,
            {"warning_id": DEMO_IDS["warning"], "candidate_id": candidate_id},
        ),
        (
            "context_retrievals",
            """
            INSERT INTO context_retrievals
                (retrieval_id, session_id, context_id, relevance_score, retrieval_method)
            VALUES
                (:retrieval_id, :session_id, :context_id, 0.96, 'keyword')
            ON CONFLICT DO NOTHING
            """,
            {"retrieval_id": DEMO_IDS["retrieval"], "session_id": session_id, "context_id": context_id},
        ),
        (
            "story_reviews",
            """
            INSERT INTO story_reviews (review_id, candidate_id, reviewer_id, decision, comments)
            VALUES
                (:review_id, :candidate_id, :user_id, 'approved', 'Demo story approved for review flow testing.')
            ON CONFLICT DO NOTHING
            """,
            {"review_id": DEMO_IDS["review"], "candidate_id": candidate_id, "user_id": user_id},
        ),
        (
            "story_revisions",
            """
            INSERT INTO story_revisions
                (revision_id, candidate_id, revision_number, user_story,
                 acceptance_criteria_snapshot, revision_type, edited_by)
            VALUES
                (:revision_id, :candidate_id, 1,
                 'As a student, I want to book an available tutoring slot, so that I can receive tutoring.',
                 CAST(:criteria AS jsonb), 'original', :user_id)
            ON CONFLICT DO NOTHING
            """,
            {
                "revision_id": DEMO_IDS["revision"],
                "candidate_id": candidate_id,
                "criteria": json.dumps(SAMPLE_CRITERIA),
                "user_id": user_id,
            },
        ),
        (
            "approved_stories",
            """
            INSERT INTO approved_stories
                (approved_story_id, candidate_id, requirement_id, approved_story, approved_by)
            VALUES
                (:approved_story_id, :candidate_id, :requirement_id,
                 'As a student, I want to book an available tutoring slot, so that I can receive tutoring.',
                 :user_id)
            ON CONFLICT DO NOTHING
            """,
            {
                "approved_story_id": approved_story_id,
                "candidate_id": candidate_id,
                "requirement_id": requirement_id,
                "user_id": user_id,
            },
        ),
        (
            "approved_acceptance_criteria",
            """
            INSERT INTO approved_acceptance_criteria
                (approved_criteria_id, approved_story_id, category, given_condition,
                 when_condition, then_result, criterion_order)
            VALUES
                (:approved_criteria_id, :approved_story_id, :category, :given_condition,
                 :when_condition, :then_result, :position)
            ON CONFLICT DO NOTHING
            """,
            {
                "approved_criteria_id": DEMO_IDS["approved_criterion_one"],
                "approved_story_id": approved_story_id,
                **SAMPLE_CRITERIA[0],
                "position": 1,
            },
        ),
        (
            "approved_acceptance_criteria",
            """
            INSERT INTO approved_acceptance_criteria
                (approved_criteria_id, approved_story_id, category, given_condition,
                 when_condition, then_result, criterion_order)
            VALUES
                (:approved_criteria_id, :approved_story_id, :category, :given_condition,
                 :when_condition, :then_result, :position)
            ON CONFLICT DO NOTHING
            """,
            {
                "approved_criteria_id": DEMO_IDS["approved_criterion_two"],
                "approved_story_id": approved_story_id,
                **SAMPLE_CRITERIA[1],
                "position": 2,
            },
        ),
    ]

    inserted: dict[str, int] = {}
    for table, statement, parameters in rows:
        result = connection.execute(text(statement), parameters)
        inserted[table] = inserted.get(table, 0) + max(result.rowcount, 0)
    return inserted


def seed_demo_data(dry_run: bool = False) -> dict[str, int]:
    if dry_run:
        with engine.connect() as connection:
            transaction = connection.begin()
            inserted = _insert_demo_rows(connection)
            transaction.rollback()
            return inserted
    with engine.begin() as connection:
        return _insert_demo_rows(connection)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Insert one linked demo workflow across the existing Synapse tables."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise all inserts in a transaction and roll them back.",
    )
    args = parser.parse_args()

    inserted = seed_demo_data(dry_run=args.dry_run)
    verb = "Would insert" if args.dry_run else "Inserted"
    print(f"{verb} demo rows (safe to rerun; existing rows are not changed):")
    for table, count in inserted.items():
        print(f"  {table}: {count}")


if __name__ == "__main__":
    main()
