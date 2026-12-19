import pytest
from pydantic import ValidationError

from app.model_service import InvalidModelOutputError, ModelService
from app.schemas import GenerateUserStoriesResponse


def test_json_parser_accepts_fenced_json():
    payload = ModelService._parse_json_object('```json\n{"generated_context":"Evidence"}\n```')
    assert payload == {"generated_context": "Evidence"}


def test_json_parser_rejects_empty_and_malformed_output():
    with pytest.raises(InvalidModelOutputError, match="empty"):
        ModelService._parse_json_object(" \n ")
    with pytest.raises(InvalidModelOutputError, match="malformed"):
        ModelService._parse_json_object('{"candidates": [}')


def test_story_response_requires_three_distinct_candidates():
    candidates = [
        {"candidate_number": 1, "user_story": "Story one", "focus": "Focus one"},
        {"candidate_number": 2, "user_story": "Story two", "focus": "Focus two"},
        {"candidate_number": 3, "user_story": "Story three", "focus": "Focus three"},
    ]
    assert len(GenerateUserStoriesResponse.model_validate(
        {"requirement_id": "REQ-1", "candidates": candidates, "status": "completed"}
    ).candidates) == 3

    candidates[2]["user_story"] = " story   one "
    with pytest.raises(ValidationError, match="distinct"):
        GenerateUserStoriesResponse.model_validate(
            {"requirement_id": "REQ-1", "candidates": candidates, "status": "completed"}
        )
