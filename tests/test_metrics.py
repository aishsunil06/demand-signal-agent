import pytest

from evals.metrics import (
    GATED_METRICS,
    compare_to_baseline,
    macro_f1,
    normalise_text,
    score_runs,
    token_f1,
)

GOLD = {
    "entity": "espresso machines",
    "event_type": "shortage",
    "direction": "increase",
    "magnitude": "high",
    "numeric_magnitude": None,
    "evidence_span": "completely out of stock",
}
TEXT = "espresso machines are completely out of stock at every store"


def run(record, **overrides):
    base = dict(
        example_id="ex_1",
        text=TEXT,
        gold=GOLD,
        record=record,
        status="finalized",
        steps=3,
        tool_calls=["search_examples", "validate_record", "finalize"],
        valid=True,
        recovered_from_error=False,
        saw_tool_error=False,
        rejected_finalizes=0,
        elapsed_s=5.0,
    )
    base.update(overrides)
    return base


def test_normalise_strips_case_accents_and_punctuation():
    assert normalise_text("Café's — Espresso!") == "cafe s espresso"


def test_token_f1_bounds():
    assert token_f1("a b", "a b") == 1.0
    assert token_f1("x", "y") == 0.0
    assert 0 < token_f1("espresso machines are out", "espresso machines") < 1


def test_token_f1_handles_nulls():
    assert token_f1(None, None) == 1.0
    assert token_f1(None, "x") == 0.0
    assert token_f1("x", None) == 0.0


def test_macro_f1_punishes_majority_guessing():
    """Accuracy would say 0.90 here; macro-F1 is the metric that notices."""
    pairs = [("a", "a")] * 9 + [("a", "b")]
    accuracy = sum(1 for p, g in pairs if p == g) / len(pairs)
    assert accuracy == 0.9
    assert macro_f1(pairs) < 0.6


def test_macro_f1_is_perfect_when_everything_matches():
    assert macro_f1([("a", "a"), ("b", "b"), ("c", "c")]) == 1.0


def test_perfect_run_scores_one():
    """The retrieval metrics in GATED_METRICS come from a separate, model-free
    pass, so only the run-scored subset is checked here."""
    metrics = score_runs([run(dict(GOLD))])
    checked = [key for key in GATED_METRICS if key in metrics]
    assert len(checked) >= 5
    for key in checked:
        assert metrics[key] == pytest.approx(1.0)


def test_ungrounded_evidence_is_caught():
    """A span that is not in the input is a fabrication, scored separately."""
    hallucinated = {**GOLD, "evidence_span": "demand surged 400 percent"}
    metrics = score_runs([run(hallucinated)])
    assert metrics["evidence_grounded"] == 0.0


def test_wrong_but_real_span_is_grounded_yet_scores_low_on_overlap():
    metrics = score_runs([run({**GOLD, "evidence_span": "at every store"})])
    assert metrics["evidence_grounded"] == 1.0
    assert metrics["evidence_token_f1"] < 1.0


def test_empty_span_is_not_grounded():
    assert score_runs([run({**GOLD, "evidence_span": ""})])["evidence_grounded"] == 0.0


def test_behaviour_metrics_are_aggregated():
    runs = [
        run(dict(GOLD)),
        run(dict(GOLD), status="budget_exhausted", valid=False, steps=8),
    ]
    metrics = score_runs(runs)
    assert metrics["finalized"] == 0.5
    assert metrics["schema_valid"] == 0.5
    assert metrics["mean_steps"] == 5.5
    assert metrics["statuses"] == {"budget_exhausted": 1, "finalized": 1}


def test_error_recovery_is_measured_over_runs_that_errored():
    runs = [
        run(dict(GOLD), saw_tool_error=True, recovered_from_error=True),
        run(dict(GOLD), saw_tool_error=True, recovered_from_error=False),
        run(dict(GOLD)),
    ]
    metrics = score_runs(runs)
    assert metrics["tool_error_rate"] == pytest.approx(2 / 3)
    assert metrics["error_recovery_rate"] == 0.5


def test_empty_run_list_raises():
    with pytest.raises(ValueError):
        score_runs([])


def test_gate_passes_on_an_improvement():
    passed, failures = compare_to_baseline({"schema_valid": 1.0}, {"schema_valid": 0.8})
    assert passed and not failures


def test_gate_tolerates_small_noise():
    """The backend is sampled; a gate that fires on noise gets turned off."""
    passed, _ = compare_to_baseline(
        {"schema_valid": 0.97}, {"schema_valid": 1.0}, tolerance=0.05
    )
    assert passed


def test_gate_fails_on_a_real_drop():
    passed, failures = compare_to_baseline(
        {"evidence_grounded": 0.5}, {"evidence_grounded": 1.0}
    )
    assert not passed
    assert "evidence_grounded" in failures[0]


def test_gate_reports_a_missing_metric():
    passed, failures = compare_to_baseline({}, {"schema_valid": 1.0})
    assert not passed
    assert "missing" in failures[0]


def test_gate_ignores_metrics_absent_from_the_baseline():
    passed, _ = compare_to_baseline({"schema_valid": 0.1}, {})
    assert passed
