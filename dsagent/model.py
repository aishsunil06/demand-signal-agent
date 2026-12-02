"""Model backends behind one interface.

The agent loop asks a backend for one thing: given the conversation so far,
what tool should be called next? That is `ModelStep`. Keeping the interface
this narrow is what lets the same loop run against a live model, a recorded
transcript, or a hand-written script in a unit test.

``ClaudeCLIClient``
    Drives the local ``claude`` CLI in print mode with a JSON schema, so the
    step always parses. Used for real runs; needs no API key because the CLI
    carries its own credentials.

``ReplayClient``
    Replays steps captured from an earlier live run. CI gets an end-to-end
    exercise of the loop, the tools and the scorer with no network call and no
    nondeterminism.

``ScriptedClient``
    A fixed list of steps, for unit tests of loop behaviour (budget
    exhaustion, invalid-tool recovery, rejected finalize).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = "sonnet"
DEFAULT_TIMEOUT_S = 120


@dataclass(frozen=True)
class ModelStep:
    """One decision: a tool name, its arguments, and the stated reason."""

    tool: str
    arguments: dict[str, Any]
    reasoning: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class ModelError(Exception):
    """The backend could not produce a step at all (timeout, crash, no JSON)."""


class ModelClient(Protocol):
    name: str

    def next_step(
        self, system_prompt: str, transcript: list[dict[str, Any]]
    ) -> ModelStep: ...


STEP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reasoning", "tool", "arguments"],
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "One or two sentences on why this tool, now.",
        },
        "tool": {
            "type": "string",
            "enum": [
                "search_examples",
                "lookup_guideline",
                "validate_record",
                "finalize",
            ],
        },
        "arguments": {
            "type": "object",
            "description": "Arguments for the chosen tool.",
            "additionalProperties": True,
        },
    },
}


def render_transcript(transcript: list[dict[str, Any]]) -> str:
    """Flatten the loop state into the single prompt string the CLI takes."""
    lines: list[str] = []
    for entry in transcript:
        role = entry["role"]
        if role == "input":
            lines.append(f"INPUT TEXT:\n{entry['text']}")
        elif role == "action":
            lines.append(
                f"YOU CALLED: {entry['tool']}("
                f"{json.dumps(entry['arguments'], ensure_ascii=False)})"
            )
        elif role == "observation":
            lines.append(
                f"RESULT:\n{json.dumps(entry['result'], ensure_ascii=False, indent=2)}"
            )
        elif role == "note":
            lines.append(f"NOTE: {entry['text']}")
    lines.append("What is your next tool call?")
    return "\n\n".join(lines)


class ClaudeCLIClient:
    """Drives ``claude -p`` with a JSON schema so each step parses."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        binary: str | None = None,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.binary = binary or shutil.which("claude") or "claude"
        self.name = f"claude-cli:{model}"
        self.total_cost_usd = 0.0
        self.total_calls = 0

    def _command(self, system_prompt: str) -> list[str]:
        return [
            self.binary,
            "-p",
            "--model",
            self.model,
            "--output-format",
            "json",
            "--append-system-prompt",
            system_prompt,
            "--json-schema",
            json.dumps(STEP_JSON_SCHEMA),
            # The agent's only capabilities are the tools in this package, so
            # the CLI's own tools, settings, MCP servers and session state are
            # all switched off. Without this the backend is not reproducible
            # and the run is not really measuring this agent.
            "--tools",
            "",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]

    def next_step(
        self, system_prompt: str, transcript: list[dict[str, Any]]
    ) -> ModelStep:
        prompt = render_transcript(transcript)
        try:
            completed = subprocess.run(
                self._command(system_prompt),
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env={**os.environ, "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1"},
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelError(f"model timed out after {self.timeout_s}s") from exc

        if completed.returncode != 0:
            raise ModelError(
                f"model exited {completed.returncode}: {completed.stderr.strip()[:400]}"
            )

        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise ModelError(
                f"model output was not JSON: {completed.stdout[:300]}"
            ) from exc

        self.total_calls += 1
        self.total_cost_usd += float(envelope.get("total_cost_usd") or 0.0)

        payload = envelope.get("structured_output")
        if payload is None:
            # Older CLI builds only populate `result`, as a JSON string.
            try:
                payload = json.loads(envelope.get("result", ""))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ModelError("model returned no structured output") from exc

        return ModelStep(
            tool=payload.get("tool", ""),
            arguments=payload.get("arguments") or {},
            reasoning=payload.get("reasoning", ""),
            raw=payload,
        )


class ScriptedClient:
    """Returns pre-written steps in order; raises when the script runs out."""

    def __init__(self, steps: list[ModelStep], name: str = "scripted") -> None:
        self._steps = list(steps)
        self._index = 0
        self.name = name
        self.total_cost_usd = 0.0
        self.total_calls = 0

    def next_step(
        self, system_prompt: str, transcript: list[dict[str, Any]]
    ) -> ModelStep:
        if self._index >= len(self._steps):
            raise ModelError("scripted client exhausted")
        step = self._steps[self._index]
        self._index += 1
        self.total_calls += 1
        return step


class ReplayClient:
    """Replays steps recorded by `dsagent.trace`, keyed by example id.

    The replayed run re-executes the real tools, so a change that breaks
    retrieval or the validator still fails here — only the model's choices are
    frozen, not their consequences.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.name = f"replay:{self.path.name}"
        self.total_cost_usd = 0.0
        self.total_calls = 0
        self._by_example: dict[str, list[ModelStep]] = {}
        self._cursor: dict[str, int] = {}
        self._active: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"no recorded trace at {self.path}")
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("event") != "step":
                    continue
                self._by_example.setdefault(record["example_id"], []).append(
                    ModelStep(
                        tool=record["tool"],
                        arguments=record.get("arguments") or {},
                        reasoning=record.get("reasoning", ""),
                    )
                )

    @property
    def example_ids(self) -> list[str]:
        return sorted(self._by_example)

    def bind(self, example_id: str) -> None:
        """Point the replay at one example's recorded steps, from the start."""
        if example_id not in self._by_example:
            raise ModelError(f"no recorded steps for {example_id!r}")
        self._active = example_id
        self._cursor[example_id] = 0

    def next_step(
        self, system_prompt: str, transcript: list[dict[str, Any]]
    ) -> ModelStep:
        if self._active is None:
            raise ModelError("ReplayClient.bind() must be called before next_step()")
        steps = self._by_example[self._active]
        index = self._cursor[self._active]
        if index >= len(steps):
            raise ModelError(
                f"recorded steps for {self._active!r} exhausted after {index}"
            )
        self._cursor[self._active] = index + 1
        self.total_calls += 1
        return steps[index]
