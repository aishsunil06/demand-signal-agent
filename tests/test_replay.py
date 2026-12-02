"""End-to-end over the committed trace: the loop, the tools and the scorer.

Only the model's *choices* are frozen. The tools re-execute for real, the
validator re-runs, and the scorer re-scores, so a change that breaks any of
those fails here — with no model call, no API key and no network.
"""

import json
from pathlib import Path

import pytest

from dsagent.agent import Agent
from dsagent.model import ModelError, ReplayClient
from dsagent.tools import ToolBox
from evals.metrics import score_runs

TRACE = Path("evals/recorded_trace.jsonl")
BASELINE = Path("evals/baseline.json")

pytestmark = pytest.mark.skipif(not TRACE.exists(), reason="no recorded trace committed")


@pytest.fixture(scope="module")
def client():
    return ReplayClient(TRACE)


def test_trace_covers_the_golden_set(client, split):
    _, golden = split
    recorded = set(client.example_ids)
    assert {e.example_id for e in golden} <= recorded


def test_replay_reproduces_a_run(client, retriever, split):
    _, golden = split
    example = golden[0]
    client.bind(example.example_id)
    result = Agent(client, ToolBox(retriever)).run(example.text, example.example_id)
    assert result.status == "finalized"
    assert result.valid


def test_bind_is_required(retriever):
    client = ReplayClient(TRACE)
    with pytest.raises(ModelError, match="bind"):
        client.next_step("system", [])


def test_unknown_example_raises(client):
    with pytest.raises(ModelError, match="no recorded steps"):
        client.bind("ex_does_not_exist")


def test_bind_rewinds_the_cursor(client, retriever, split):
    """Each example starts from its own first step, however often it is run."""
    _, golden = split
    example = golden[0]
    records = []
    for _ in range(2):
        client.bind(example.example_id)
        records.append(
            Agent(client, ToolBox(retriever)).run(example.text, example.example_id).record
        )
    assert records[0] == records[1]


def test_whole_golden_set_replays_and_scores(client, retriever, split):
    _, golden = split
    runs = []
    for example in golden:
        client.bind(example.example_id)
        result = Agent(client, ToolBox(retriever)).run(example.text, example.example_id)
        runs.append(
            {
                "example_id": example.example_id,
                "text": example.text,
                "gold": example.label,
                "record": result.record,
                "status": result.status,
                "steps": result.steps,
                "tool_calls": result.tool_calls,
                "valid": result.valid,
                "recovered_from_error": result.recovered_from_error,
                "saw_tool_error": False,
                "rejected_finalizes": result.rejected_finalizes,
                "elapsed_s": result.elapsed_s,
            }
        )
    metrics = score_runs(runs)
    assert metrics["n_examples"] == len(golden)
    assert metrics["schema_valid"] == 1.0


@pytest.mark.skipif(not BASELINE.exists(), reason="no baseline committed")
def test_baseline_covers_every_gated_metric():
    from evals.metrics import GATED_METRICS

    baseline = json.loads(BASELINE.read_text())["metrics"]
    missing = [m for m in GATED_METRICS if m not in baseline]
    assert not missing, f"baseline is missing gated metrics: {missing}"
