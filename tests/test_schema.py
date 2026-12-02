import pytest

from dsagent.schema import (
    EVENT_TYPES,
    FIELD_ORDER,
    coerce_record,
    empty_record,
    validate_record,
)


def good_record(**overrides):
    record = {
        "entity": "espresso machines",
        "event_type": "shortage",
        "direction": "increase",
        "magnitude": "high",
        "numeric_magnitude": None,
        "evidence_span": "out of stock",
    }
    record.update(overrides)
    return record


def test_empty_record_is_valid():
    valid, problems = validate_record(empty_record())
    assert valid, problems


def test_good_record_is_valid():
    assert validate_record(good_record())[0]


@pytest.mark.parametrize("field", FIELD_ORDER)
def test_every_missing_field_is_reported(field):
    record = good_record()
    del record[field]
    valid, problems = validate_record(record)
    assert not valid
    assert any(field in problem for problem in problems)


def test_all_problems_are_reported_at_once():
    """The agent gets one turn per tool call, so one problem per call is slow."""
    valid, problems = validate_record(
        {"event_type": "nope", "direction": "nope", "magnitude": "nope"}
    )
    assert not valid
    assert len(problems) >= 6


def test_explicit_numeric_requires_a_number():
    valid, problems = validate_record(
        good_record(magnitude="explicit_numeric", numeric_magnitude=None)
    )
    assert not valid
    assert any("numeric_magnitude is null" in p for p in problems)


def test_number_without_explicit_numeric_is_rejected():
    valid, problems = validate_record(good_record(magnitude="high", numeric_magnitude=30))
    assert not valid
    assert any("use 'explicit_numeric'" in p for p in problems)


def test_unexpected_fields_are_rejected():
    valid, problems = validate_record(good_record(confidence=0.9))
    assert not valid
    assert any("confidence" in p for p in problems)


def test_entity_may_be_null():
    assert validate_record(good_record(entity=None))[0]


def test_non_dict_does_not_raise():
    for value in (None, [], "record", 3):
        valid, problems = validate_record(value)
        assert not valid and problems


def test_invalid_event_type_lists_the_alternatives():
    _, problems = validate_record(good_record(event_type="stockout"))
    assert any(all(t in p for t in EVENT_TYPES[:2]) for p in problems)


def test_coerce_always_produces_a_valid_record():
    for broken in (
        None,
        {},
        {"event_type": "nope", "magnitude": "low", "numeric_magnitude": 5},
        {"entity": 42, "evidence_span": None},
        good_record(magnitude="explicit_numeric", numeric_magnitude=None),
    ):
        assert validate_record(coerce_record(broken))[0]
