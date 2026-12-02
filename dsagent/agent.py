"""The agent loop.

A plain observe/decide/act cycle: the model picks one tool, the tool runs, the
result goes back into the transcript, repeat until `finalize` is accepted or
the step budget runs out.

Three decisions are worth naming, because they are what the eval measures:

**The step budget is hard.** A run that exhausts it is recorded as
``budget_exhausted`` and scored on whatever the last valid draft was, or on an
empty record if there was none. Letting a stuck run continue would turn a
latency problem into a cost problem and hide it from the metrics.

**Tool errors are observations, not exceptions.** An unknown tool name or a
malformed argument comes back as a normal result and the model gets another
turn. `recovered_from_error` in the result records whether it used it.

**A rejected `finalize` does not end the run.** `finalize` validates, and on
failure returns the problems and continues. This is the single biggest source
of valid output: the first draft is frequently invalid in exactly one field.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from dsagent.model import ModelClient, ModelError
from dsagent.schema import FIELD_ORDER, empty_record, validate_record
from dsagent.tools import ToolBox, render_tool_prompt
from dsagent.trace import TraceWriter

DEFAULT_MAX_STEPS = 8

SYSTEM_PROMPT = """You extract one structured demand signal from a short piece \
of text — a news snippet or a product review.

A demand signal says: what thing is being talked about, what happened to it, \
and which way that pushes demand for it.

You work by calling tools, one per turn. Do not guess from the text alone when \
a tool can tell you: the labeled examples show how annotators actually decided \
borderline cases, and the guidelines give the written rule. Prefer the \
annotators' observed behaviour over your own intuition where they disagree.

{tools}

Method that works well:
1. search_examples with the input text, to see how similar texts were labeled.
2. lookup_guideline for any field the examples leave ambiguous.
3. validate_record on your draft.
4. finalize.

Rules for the record itself:
- evidence_span must be an exact substring of the input text, copied verbatim, \
including case and punctuation. It is the shortest span that justifies the \
direction you chose.
- entity is the specific thing demand is about, or null if the text names none.
- numeric_magnitude is set only when magnitude is "explicit_numeric", and it is \
the number as stated in the text.
- Do not add fields that are not in the list above."""


@dataclass
class AgentResult:
    example_id: str
    record: dict[str, Any]
    status: str  # finalized | budget_exhausted | model_error
    steps: int
    tool_calls: list[str] = field(default_factory=list)
    valid: bool = False
    recovered_from_error: bool = False
    rejected_finalizes: int = 0
    elapsed_s: float = 0.0
    error: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        model: ModelClient,
        toolbox: ToolBox,
        max_steps: int = DEFAULT_MAX_STEPS,
        tracer: TraceWriter | None = None,
        extra_instructions: str = "",
    ) -> None:
        self.model = model
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.tracer = tracer or TraceWriter(None)
        self.system_prompt = SYSTEM_PROMPT.format(tools=render_tool_prompt())
        if extra_instructions:
            # Used by the ablation arms. An arm that removes the agent's turns
            # has to say so, or it is not measuring the alternative approach —
            # it is measuring a model that budgeted for turns it did not get.
            self.system_prompt += f"\n\n{extra_instructions}"

    def run(self, text: str, example_id: str = "adhoc") -> AgentResult:
        started = time.monotonic()
        transcript: list[dict[str, Any]] = [{"role": "input", "text": text}]
        tool_calls: list[str] = []
        last_valid_draft: dict[str, Any] | None = None
        recovered = False
        saw_error = False
        rejected_finalizes = 0

        self.tracer.emit(
            "run_start", example_id=example_id, text=text, model=self.model.name
        )

        for step_index in range(self.max_steps):
            try:
                step = self.model.next_step(self.system_prompt, transcript)
            except ModelError as exc:
                self.tracer.emit("model_error", example_id=example_id, error=str(exc))
                return AgentResult(
                    example_id=example_id,
                    record=last_valid_draft or empty_record(),
                    status="model_error",
                    steps=step_index,
                    tool_calls=tool_calls,
                    valid=last_valid_draft is not None,
                    recovered_from_error=recovered,
                    rejected_finalizes=rejected_finalizes,
                    elapsed_s=time.monotonic() - started,
                    error=str(exc),
                    transcript=transcript,
                )

            self.tracer.emit(
                "step",
                example_id=example_id,
                index=step_index,
                tool=step.tool,
                arguments=step.arguments,
                reasoning=step.reasoning,
            )
            tool_calls.append(step.tool)
            transcript.append(
                {"role": "action", "tool": step.tool, "arguments": step.arguments}
            )

            result = self.toolbox.call(step.tool, step.arguments)
            self.tracer.emit(
                "observation", example_id=example_id, index=step_index, result=result
            )
            transcript.append({"role": "observation", "result": result})

            if "error" in result:
                saw_error = True
            elif saw_error:
                # The previous turn errored and this one did not: the model
                # read the error and corrected itself.
                recovered = True
                saw_error = False

            # Track the best draft seen, so a run that later runs out of
            # budget is still scored on its real work rather than on nothing.
            candidate = (
                step.arguments.get("record")
                if step.tool in ("validate_record", "finalize")
                else None
            )
            if isinstance(candidate, dict):
                is_valid, _ = validate_record(candidate)
                if is_valid:
                    last_valid_draft = {k: candidate[k] for k in FIELD_ORDER}

            if step.tool == "finalize":
                if result.get("accepted"):
                    record = {k: result["record"][k] for k in FIELD_ORDER}
                    self.tracer.emit(
                        "run_end",
                        example_id=example_id,
                        status="finalized",
                        steps=step_index + 1,
                        record=record,
                    )
                    return AgentResult(
                        example_id=example_id,
                        record=record,
                        status="finalized",
                        steps=step_index + 1,
                        tool_calls=tool_calls,
                        valid=True,
                        recovered_from_error=recovered,
                        rejected_finalizes=rejected_finalizes,
                        elapsed_s=time.monotonic() - started,
                        transcript=transcript,
                    )
                rejected_finalizes += 1

        self.tracer.emit(
            "run_end",
            example_id=example_id,
            status="budget_exhausted",
            steps=self.max_steps,
            record=last_valid_draft,
        )
        return AgentResult(
            example_id=example_id,
            record=last_valid_draft or empty_record(),
            status="budget_exhausted",
            steps=self.max_steps,
            tool_calls=tool_calls,
            valid=last_valid_draft is not None,
            recovered_from_error=recovered,
            rejected_finalizes=rejected_finalizes,
            elapsed_s=time.monotonic() - started,
            transcript=transcript,
        )
