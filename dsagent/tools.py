"""The tools the agent may call, and the dispatcher that runs them.

Four tools, chosen so that each one answers a question the model cannot answer
from the input text alone:

``search_examples``   what did annotators do with texts like this one?
``lookup_guideline``  what is the written rule for this field?
``validate_record``   is this draft actually well-formed?
``finalize``          commit this record and stop.

Every tool returns a JSON-serialisable dict and never raises: a tool that
throws ends the run, whereas a tool that returns ``{"error": ...}`` gives the
model a turn to recover, which is the behaviour being measured.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from dsagent.retrieval import Retriever
from dsagent.schema import (
    DIRECTIONS,
    EVENT_TYPES,
    FIELD_ORDER,
    MAGNITUDES,
    validate_record,
)

MAX_SEARCH_LIMIT = 6


class ToolError(Exception):
    """Raised only for a programming error in the harness, never model input."""


def tool_specifications() -> list[dict[str, Any]]:
    """Machine-readable tool descriptions, rendered into the system prompt.

    Kept as data rather than prose so the prompt and the dispatcher cannot
    drift apart — `test_tools.py` asserts the two agree.
    """
    return [
        {
            "name": "search_examples",
            "description": (
                "Semantic search over labeled examples the annotators already "
                "decided. Use it to see how texts like this one were labeled. "
                "Returns each example's text and its gold label."
            ),
            "arguments": {
                "query": "string — the text or phrasing to find neighbours for",
                "limit": f"integer, optional, 1..{MAX_SEARCH_LIMIT} (default 3)",
            },
        },
        {
            "name": "lookup_guideline",
            "description": (
                "Semantic search over the written annotation guidelines. Use it "
                "when unsure what a field means or how a borderline case is "
                "meant to be labeled."
            ),
            "arguments": {
                "topic": "string — e.g. 'how is magnitude decided'",
                "limit": f"integer, optional, 1..{MAX_SEARCH_LIMIT} (default 2)",
            },
        },
        {
            "name": "validate_record",
            "description": (
                "Check a draft record against the schema. Returns every problem "
                "at once. Call this before finalize."
            ),
            "arguments": {"record": "object — the draft record"},
        },
        {
            "name": "finalize",
            "description": (
                "Submit the final record and end the run. The record must be "
                "schema-valid; an invalid record is rejected and the run "
                "continues."
            ),
            "arguments": {"record": "object — the final record"},
        },
    ]


def _clamp_limit(value: Any, default: int) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(MAX_SEARCH_LIMIT, limit))


class ToolBox:
    """Binds the tool names to a concrete retriever and records usage.

    ``exclude_ids`` hides specific documents from every search this toolbox
    performs. Under leave-one-out evaluation that is the example currently
    being extracted: without it the agent retrieves the answer to its own
    question and the eval measures nothing.
    """

    def __init__(
        self, retriever: Retriever, exclude_ids: frozenset[str] = frozenset()
    ) -> None:
        self.retriever = retriever
        self.exclude_ids = exclude_ids
        self.call_counts: dict[str, int] = {}

    # -- individual tools -------------------------------------------------

    def search_examples(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return {"error": "search_examples requires a non-empty string 'query'"}
        limit = _clamp_limit(arguments.get("limit"), 3)
        hits = self.retriever.search(
            query, limit=limit, kind="example", exclude=self.exclude_ids
        )
        return {
            "results": [
                {
                    "text": hit.document.text,
                    "label": hit.document.metadata.get("label"),
                    "similarity": round(hit.score, 4),
                }
                for hit in hits
            ]
        }

    def lookup_guideline(self, arguments: dict[str, Any]) -> dict[str, Any]:
        topic = arguments.get("topic") or arguments.get("query")
        if not isinstance(topic, str) or not topic.strip():
            return {"error": "lookup_guideline requires a non-empty string 'topic'"}
        limit = _clamp_limit(arguments.get("limit"), 2)
        hits = self.retriever.search(topic, limit=limit, kind="guideline")
        return {
            "results": [
                {
                    "heading": hit.document.metadata.get("heading"),
                    "text": hit.document.text,
                    "similarity": round(hit.score, 4),
                }
                for hit in hits
            ]
        }

    def validate_record(self, arguments: dict[str, Any]) -> dict[str, Any]:
        record = arguments.get("record")
        valid, problems = validate_record(record)
        return {"valid": valid, "problems": problems}

    def finalize(self, arguments: dict[str, Any]) -> dict[str, Any]:
        record = arguments.get("record")
        valid, problems = validate_record(record)
        if not valid:
            return {
                "accepted": False,
                "problems": problems,
                "hint": "fix these and call finalize again",
            }
        return {"accepted": True, "record": record}

    # -- dispatch ---------------------------------------------------------

    def handlers(self) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
        return {
            "search_examples": self.search_examples,
            "lookup_guideline": self.lookup_guideline,
            "validate_record": self.validate_record,
            "finalize": self.finalize,
        }

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        """Run a tool. Unknown names and bad arguments come back as errors."""
        handler = self.handlers().get(name)
        if handler is None:
            return {
                "error": f"unknown tool {name!r}",
                "available": sorted(self.handlers()),
            }
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            # Some models hand back the argument object as a JSON string.
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {"error": f"arguments for {name} were not valid JSON"}
        if not isinstance(arguments, dict):
            return {"error": f"arguments for {name} must be an object"}

        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        return handler(arguments)


def render_tool_prompt() -> str:
    """The tool section of the system prompt, generated from the specs."""
    lines = ["You can call exactly one tool per turn. The tools are:", ""]
    for spec in tool_specifications():
        lines.append(f"- {spec['name']}: {spec['description']}")
        for arg_name, arg_doc in spec["arguments"].items():
            lines.append(f"    {arg_name}: {arg_doc}")
        lines.append("")
    lines.append("The record you are building has exactly these fields:")
    lines.append(f"  {', '.join(FIELD_ORDER)}")
    lines.append(f"  event_type must be one of: {', '.join(EVENT_TYPES)}")
    lines.append(f"  direction must be one of: {', '.join(DIRECTIONS)}")
    lines.append(f"  magnitude must be one of: {', '.join(MAGNITUDES)}")
    return "\n".join(lines)
