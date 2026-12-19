from pathlib import Path
from uuid import UUID

from app.models import Requirement
from scripts.import_requirements import _requirement_uuid, import_requirements

PROJECT_ID = "00000000-0000-0000-0000-000000000001"


def _input_file(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "requirements.csv"
    headers = ["requirement_id", "project_id", "title", "validated_requirement"]
    path.write_text(
        ",".join(headers)
        + "\n"
        + "\n".join(",".join(row.get(header, "") for header in headers) for row in rows),
        encoding="utf-8",
    )
    return path


def test_imports_valid_rows_as_draft(tmp_path, test_session_factory):
    path = _input_file(
        tmp_path,
        [
            {
                "requirement_id": "REQ-IMPORT-1",
                "project_id": PROJECT_ID,
                "title": "Tutor search",
                "validated_requirement": "A learner can search tutors.",
            }
        ],
    )

    summary = import_requirements(path, session_factory=test_session_factory)

    assert summary.imported == 1
    with test_session_factory() as session:
        requirement = session.get(Requirement, _requirement_uuid("REQ-IMPORT-1", UUID(PROJECT_ID)))
        assert requirement.validation_status == "draft"
        assert requirement.description == "A learner can search tutors."
        assert requirement.title == "Tutor search"


def test_invalid_and_duplicate_rows_are_reported(tmp_path, test_session_factory):
    path = _input_file(
        tmp_path,
        [
            {"requirement_id": "REQ-IMPORT-2", "project_id": PROJECT_ID, "validated_requirement": ""},
            {"requirement_id": "", "project_id": PROJECT_ID, "validated_requirement": "Missing ID"},
            {"requirement_id": "REQ-IMPORT-3", "project_id": PROJECT_ID, "validated_requirement": "Valid"},
            {"requirement_id": "REQ-IMPORT-3", "project_id": PROJECT_ID, "validated_requirement": "Duplicate"},
        ],
    )

    summary = import_requirements(path, session_factory=test_session_factory)

    assert summary.imported == 1
    assert summary.duplicates == 1
    assert summary.invalid == 2


def test_dry_run_and_rerun_do_not_change_existing_records(tmp_path, test_session_factory):
    path = _input_file(
        tmp_path,
        [{"requirement_id": "REQ-IMPORT-4", "project_id": PROJECT_ID, "validated_requirement": "Imported text"}],
    )

    dry_run = import_requirements(path, dry_run=True, session_factory=test_session_factory)
    assert dry_run.imported == 1
    with test_session_factory() as session:
        assert session.get(Requirement, _requirement_uuid("REQ-IMPORT-4", UUID(PROJECT_ID))) is None

    first = import_requirements(path, session_factory=test_session_factory)
    assert first.imported == 1
    with test_session_factory() as session:
        requirement = session.get(Requirement, _requirement_uuid("REQ-IMPORT-4", UUID(PROJECT_ID)))
        requirement.validation_status = "validated"
        requirement.description = "Human-reviewed text"
        session.commit()

    second = import_requirements(path, session_factory=test_session_factory)
    assert second.skipped == 1
    with test_session_factory() as session:
        requirement = session.get(Requirement, _requirement_uuid("REQ-IMPORT-4", UUID(PROJECT_ID)))
        assert requirement.validation_status == "validated"
        assert requirement.description == "Human-reviewed text"
