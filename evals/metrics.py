"""Scoring. One module, so the regression gate and the report cannot disagree.

Three families of number come out of a run:

*Quality* — how close the record is to the gold label, field by field.
Categorical fields get macro-F1 alongside accuracy, because the label
distribution is skewed (56 of 101 examples are ``direction=increase``) and
accuracy alone rewards a model that always guesses the majority class.

*Groundedness* — whether ``evidence_span`` is a verbatim substring of the
input. This is the hallucination check, and it is deliberately separate from
whether the span matches gold: a span that is wrong but real is a different
failure from one the model invented.

*Behaviour* — steps, tool mix, schema validity, error recovery. This is the
agent-specific half, and it is the half that moves when the loop changes
while quality stays flat.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any

from dsagent.schema import CATEGORICAL_FIELDS


def normalise_text(value: Any) -> str:
    """Casefold, strip accents and punctuation, collapse whitespace."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_f1(predicted: Any, gold: Any) -> float:
    """Bag-of-tokens F1, the standard partial-credit measure for spans.

    Entity and evidence_span are free text where "espresso machines" versus
    "espresso machine" should not score the same as a miss, but where exact
    match is still the thing worth reporting alongside it.
    """
    pred_tokens = normalise_text(predicted).split()
    gold_tokens = normalise_text(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    overlap: dict[str, int] = defaultdict(int)
    gold_counts: dict[str, int] = defaultdict(int)
    for token in gold_tokens:
        gold_counts[token] += 1
    matched = 0
    for token in pred_tokens:
        if gold_counts[token] - overlap[token] > 0:
            overlap[token] += 1
            matched += 1
    if matched == 0:
        return 0.0
    precision = matched / len(pred_tokens)
    recall = matched / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def macro_f1(pairs: list[tuple[Any, Any]]) -> float:
    """Unweighted mean of per-class F1 over every class that appears."""
    classes = {gold for _, gold in pairs} | {pred for pred, _ in pairs}
    if not classes:
        return 0.0
    scores = []
    for label in classes:
        tp = sum(1 for pred, gold in pairs if pred == label and gold == label)
        fp = sum(1 for pred, gold in pairs if pred == label and gold != label)
        fn = sum(1 for pred, gold in pairs if pred != label and gold == label)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return sum(scores) / len(scores) if scores else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example results into the metric block.

    Each entry of ``runs`` is ``{example_id, text, gold, record, status, steps,
    tool_calls, valid, recovered_from_error, rejected_finalizes, elapsed_s}``.
    """
    if not runs:
        raise ValueError("no runs to score")

    metrics: dict[str, Any] = {"n_examples": len(runs)}

    # -- quality ----------------------------------------------------------
    for field_name in CATEGORICAL_FIELDS:
        pairs = [
            (run["record"].get(field_name), run["gold"].get(field_name)) for run in runs
        ]
        metrics[f"{field_name}_accuracy"] = _mean(
            [1.0 if pred == gold else 0.0 for pred, gold in pairs]
        )
        metrics[f"{field_name}_macro_f1"] = macro_f1(pairs)

    metrics["entity_exact"] = _mean(
        [
            1.0
            if normalise_text(run["record"].get("entity"))
            == normalise_text(run["gold"].get("entity"))
            else 0.0
            for run in runs
        ]
    )
    metrics["entity_token_f1"] = _mean(
        [token_f1(run["record"].get("entity"), run["gold"].get("entity")) for run in runs]
    )
    metrics["evidence_token_f1"] = _mean(
        [
            token_f1(run["record"].get("evidence_span"), run["gold"].get("evidence_span"))
            for run in runs
        ]
    )
    metrics["numeric_exact"] = _mean(
        [
            1.0
            if run["record"].get("numeric_magnitude")
            == run["gold"].get("numeric_magnitude")
            else 0.0
            for run in runs
        ]
    )
    metrics["all_categorical_correct"] = _mean(
        [
            1.0
            if all(run["record"].get(f) == run["gold"].get(f) for f in CATEGORICAL_FIELDS)
            else 0.0
            for run in runs
        ]
    )

    # -- groundedness -----------------------------------------------------
    grounded = []
    for run in runs:
        span = run["record"].get("evidence_span") or ""
        grounded.append(1.0 if span and span in run["text"] else 0.0)
    metrics["evidence_grounded"] = _mean(grounded)

    # -- behaviour --------------------------------------------------------
    metrics["schema_valid"] = _mean([1.0 if run["valid"] else 0.0 for run in runs])
    metrics["finalized"] = _mean(
        [1.0 if run["status"] == "finalized" else 0.0 for run in runs]
    )
    metrics["mean_steps"] = _mean([float(run["steps"]) for run in runs])
    metrics["mean_latency_s"] = _mean([float(run.get("elapsed_s", 0.0)) for run in runs])
    metrics["rejected_finalize_rate"] = _mean(
        [1.0 if run.get("rejected_finalizes") else 0.0 for run in runs]
    )

    errored = [run for run in runs if run.get("saw_tool_error")]
    metrics["tool_error_rate"] = len(errored) / len(runs)
    metrics["error_recovery_rate"] = (
        _mean([1.0 if run.get("recovered_from_error") else 0.0 for run in errored])
        if errored
        else 1.0
    )

    tool_usage: dict[str, int] = defaultdict(int)
    for run in runs:
        for tool in run.get("tool_calls", []):
            tool_usage[tool] += 1
    metrics["tool_calls"] = dict(sorted(tool_usage.items()))

    status_counts: dict[str, int] = defaultdict(int)
    for run in runs:
        status_counts[run["status"]] += 1
    metrics["statuses"] = dict(sorted(status_counts.items()))

    return metrics


#: Metrics where higher is better, checked by the regression gate.
#:
#: The retrieval metrics are in here deliberately. A replayed run freezes the
#: model's choices, so on its own it cannot notice that retrieval got worse —
#: the recorded steps ask for the same tools and produce the same record
#: either way. The retrieval benchmark is deterministic and model-free, so
#: gating it is what makes chunking and embedding changes visible in CI.
GATED_METRICS = [
    "label_recall@3",
    "label_mrr",
    "event_type_macro_f1",
    "direction_macro_f1",
    "magnitude_macro_f1",
    "entity_token_f1",
    "evidence_grounded",
    "schema_valid",
    "finalized",
]


def compare_to_baseline(
    current: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.05
) -> tuple[bool, list[str]]:
    """Return ``(passed, failures)`` for the gated metrics.

    The tolerance exists because the model backend is sampled, not
    deterministic: a 1-2 point wobble between runs on 39 examples is noise, and
    a gate that fires on noise gets switched off within a week. A drop larger
    than the tolerance is treated as a real regression.
    """
    failures = []
    for metric in GATED_METRICS:
        if metric not in baseline:
            continue
        if metric not in current:
            failures.append(f"{metric}: missing from current run")
            continue
        delta = current[metric] - baseline[metric]
        if delta < -tolerance:
            failures.append(
                f"{metric}: {current[metric]:.3f} vs baseline "
                f"{baseline[metric]:.3f} ({delta:+.3f}, tolerance {tolerance:.2f})"
            )
    return (not failures), failures
