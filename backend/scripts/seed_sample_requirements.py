"""Insert draft sample requirements for an existing database project."""

import argparse
from uuid import UUID

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Requirement, RequirementProject

SAMPLE_REQUIREMENTS = [
    ("Tutor search", "A learner can search for available tutors."),
    ("Tutor profile", "A learner can view a tutor's profile."),
    ("Book a session", "A learner can book an available tutoring slot."),
    ("Cancel a session", "A learner can cancel an upcoming tutoring session."),
    ("Tutor availability", "A tutor can publish available teaching slots."),
    ("Complete a session", "A tutor can mark a booked session as completed."),
    ("Pay for a session", "A learner can pay for a confirmed tutoring session."),
    ("Session reminders", "A learner receives a reminder before a tutoring session."),
    ("Session metrics", "An administrator can view tutoring session metrics."),
    ("Accessible booking", "A learner can navigate the booking flow with a keyboard."),
]


def seed_sample_requirements(project_id: UUID) -> int:
    with SessionLocal() as session:
        if session.get(RequirementProject, project_id) is None:
            raise ValueError(f"Database project '{project_id}' does not exist.")
        existing_titles = set(
            session.scalars(
                select(Requirement.title).where(
                    Requirement.project_id == project_id,
                    Requirement.title.in_([title for title, _ in SAMPLE_REQUIREMENTS]),
                )
            )
        )
        for title, description in SAMPLE_REQUIREMENTS:
            if title not in existing_titles:
                session.add(
                    Requirement(
                        project_id=project_id,
                        title=title,
                        description=description,
                        priority="medium",
                        validation_status="draft",
                    )
                )
        inserted = len(set(title for title, _ in SAMPLE_REQUIREMENTS) - existing_titles)
        session.commit()
        return inserted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed draft sample requirements into an existing project.")
    parser.add_argument("--project-id", type=UUID, required=True, help="UUID of an existing database project.")
    args = parser.parse_args()
    print(f"Inserted {seed_sample_requirements(args.project_id)} draft sample requirements.")
