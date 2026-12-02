"""The demand-signal record: its vocabulary, its shape, and its validator.

Every component in this package agrees on this one definition. The agent emits
records in this shape, `validate_record` is exposed to the agent as a tool so it
can check its own work before finalizing, and the eval harness scores against
the same field list. Keeping one definition is what makes those three things
comparable.

The vocabularies are inherited from the upstream extraction study so that its
101 hand-labeled examples remain valid gold data here.
"""

from __future__ import annotations

from typing import Any

EVENT_TYPES = [
    "promotion",
    "shortage",
    "product_launch",
    "weather",
    "trend",
    "review",
    "other",
]
DIRECTIONS = ["increase", "decrease", "neutral", "unclear"]
MAGNITUDES = ["none", "low", "medium", "high", "explicit_numeric"]

#: Fields compared field-by-field during evaluation.
FIELD_ORDER = [
    "entity",
    "event_type",
    "direction",
    "magnitude",
    "numeric_magnitude",
    "evidence_span",
]

#: Fields scored with macro-F1 (the rest are scored with exact//fuzzy match).
CATEGORICAL_FIELDS = ["event_type", "direction", "magnitude"]


def empty_record() -> dict[str, Any]:
    """A valid record asserting nothing, used as the fallback on agent failure."""
    return {
        "entity": None,
        "event_type": "other",
        "direction": "unclear",
        "magnitude": "none",
        "numeric_magnitude": None,
        "evidence_span": "",
    }


def validate_record(record: Any) -> tuple[bool, list[str]]:
    """Return ``(is_valid, problems)``. Never raises.

    The agent calls this through the ``validate_record`` tool, so it has to
    report *every* problem it finds rather than stopping at the first: a model
    that gets one problem back at a time burns a turn per fix.
    """
    problems: list[str] = []
    if not isinstance(record, dict):
        return False, ["record is not an object"]

    for field in FIELD_ORDER:
        if field not in record:
            problems.append(f"missing field: {field}")

    unknown = sorted(set(record) - set(FIELD_ORDER))
    if unknown:
        problems.append(f"unexpected field(s): {', '.join(unknown)}")

    if record.get("event_type") not in EVENT_TYPES:
        problems.append(
            f"invalid event_type {record.get('event_type')!r}; "
            f"must be one of {', '.join(EVENT_TYPES)}"
        )
    if record.get("direction") not in DIRECTIONS:
        problems.append(
            f"invalid direction {record.get('direction')!r}; "
            f"must be one of {', '.join(DIRECTIONS)}"
        )
    if record.get("magnitude") not in MAGNITUDES:
        problems.append(
            f"invalid magnitude {record.get('magnitude')!r}; "
            f"must be one of {', '.join(MAGNITUDES)}"
        )

    entity = record.get("entity")
    if entity is not None and not isinstance(entity, str):
        problems.append(f"entity must be a string or null, got {type(entity).__name__}")

    evidence = record.get("evidence_span")
    if not isinstance(evidence, str):
        problems.append(f"evidence_span must be a string, got {type(evidence).__name__}")

    numeric = record.get("numeric_magnitude")
    if numeric is not None and not isinstance(numeric, (int, float)):
        problems.append(
            f"numeric_magnitude must be a number or null, got {type(numeric).__name__}"
        )
    if record.get("magnitude") == "explicit_numeric" and numeric is None:
        problems.append(
            "magnitude is 'explicit_numeric' but numeric_magnitude is null; "
            "either supply the number or use a qualitative magnitude"
        )
    if record.get("magnitude") != "explicit_numeric" and numeric is not None:
        problems.append(
            f"numeric_magnitude is set ({numeric}) but magnitude is "
            f"{record.get('magnitude')!r}; use 'explicit_numeric'"
        )

    return (not problems), problems


def coerce_record(record: Any) -> dict[str, Any]:
    """Best-effort repair into a *valid* record, for scoring a failed run.

    This never runs inside the agent loop — a run that cannot produce a valid
    record should be scored as the failure it is, and silently repairing it
    there would hide exactly the behaviour the eval is measuring.
    """
    out = empty_record()
    if not isinstance(record, dict):
        return out
    for field in FIELD_ORDER:
        if field in record:
            out[field] = record[field]
    if out["event_type"] not in EVENT_TYPES:
        out["event_type"] = "other"
    if out["direction"] not in DIRECTIONS:
        out["direction"] = "unclear"
    if out["magnitude"] not in MAGNITUDES:
        out["magnitude"] = "none"
    if not isinstance(out["evidence_span"], str):
        out["evidence_span"] = ""
    if out["entity"] is not None and not isinstance(out["entity"], str):
        out["entity"] = str(out["entity"])
    if not isinstance(out["numeric_magnitude"], (int, float, type(None))):
        out["numeric_magnitude"] = None
    if out["magnitude"] == "explicit_numeric" and out["numeric_magnitude"] is None:
        # The record claimed a stated number but gave none. Dropping the claim
        # is the conservative repair; inventing a number would be scored as a
        # correct extraction of something the text never said.
        out["magnitude"] = "none"
    if out["magnitude"] != "explicit_numeric":
        out["numeric_magnitude"] = None
    return out
