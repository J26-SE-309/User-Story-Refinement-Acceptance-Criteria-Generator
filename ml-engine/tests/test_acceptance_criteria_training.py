import pytest

from scripts.train_acceptance_criteria_qwen import _parse_criterion


def test_training_parser_preserves_explicit_given_when_then_fields():
    criterion = _parse_criterion(
        "Given: a tutor has an open slot.\n"
        "When: the learner books that slot.\n"
        "Then: the slot is reserved.",
        "row-1",
        "Happy Path / Success",
    )

    assert criterion == {
        "given": "a tutor has an open slot.",
        "when": "the learner books that slot.",
        "then": "the slot is reserved.",
    }


def test_training_parser_rejects_missing_fields_instead_of_inventing_targets():
    with pytest.raises(ValueError, match="missing when, then"):
        _parse_criterion(
            "Given: a tutor has an open slot.",
            "row-2",
            "Happy Path / Success",
        )
