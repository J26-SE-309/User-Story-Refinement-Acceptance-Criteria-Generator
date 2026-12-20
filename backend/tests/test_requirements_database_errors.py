import pytest
from sqlalchemy.exc import OperationalError

from app import db


@pytest.mark.parametrize(
    "path",
    (
        "/api/v1/requirements?validation_status=validated",
        "/api/v1/requirements/projects",
    ),
)
def test_requirement_lists_report_database_connection_failures_as_503(client, path):
    class FailedSession:
        def scalars(self, _statement):
            raise OperationalError("SELECT ...", {}, RuntimeError("connection refused"))

    def override_session():
        yield FailedSession()

    client.app.dependency_overrides[db.get_session] = override_session

    response = client.get(path)

    assert response.status_code == 503
    assert "story-refinement database is unavailable" in response.json()["detail"]
