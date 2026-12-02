from dsagent.agent import Agent
from dsagent.model import ModelStep, ScriptedClient
from dsagent.tools import ToolBox

VALID = {
    "entity": "espresso machines",
    "event_type": "shortage",
    "direction": "increase",
    "magnitude": "high",
    "numeric_magnitude": None,
    "evidence_span": "out of stock",
}


def agent_for(steps, retriever, max_steps=8):
    return Agent(
        ScriptedClient([ModelStep(*s) for s in steps]),
        ToolBox(retriever),
        max_steps=max_steps,
    )


def test_happy_path(retriever):
    agent = agent_for(
        [
            ("search_examples", {"query": "out of stock"}),
            ("validate_record", {"record": VALID}),
            ("finalize", {"record": VALID}),
        ],
        retriever,
    )
    result = agent.run("espresso machines out of stock", "ex_1")
    assert result.status == "finalized"
    assert result.valid
    assert result.record == VALID
    assert result.steps == 3


def test_rejected_finalize_does_not_end_the_run(retriever):
    """The commonest real failure is one bad field on the first attempt."""
    agent = agent_for(
        [
            ("finalize", {"record": {**VALID, "magnitude": "enormous"}}),
            ("finalize", {"record": VALID}),
        ],
        retriever,
    )
    result = agent.run("espresso machines out of stock", "ex_1")
    assert result.status == "finalized"
    assert result.rejected_finalizes == 1


def test_tool_error_is_an_observation_and_recovery_is_recorded(retriever):
    agent = agent_for(
        [
            ("nonexistent_tool", {}),
            ("finalize", {"record": VALID}),
        ],
        retriever,
    )
    result = agent.run("text", "ex_1")
    assert result.status == "finalized"
    assert result.recovered_from_error


def test_no_recovery_flag_when_nothing_went_wrong(retriever):
    result = agent_for([("finalize", {"record": VALID})], retriever).run("t", "ex_1")
    assert not result.recovered_from_error


def test_budget_exhaustion_is_reported_not_raised(retriever):
    agent = agent_for([("search_examples", {"query": "a"})] * 3, retriever, max_steps=3)
    result = agent.run("text", "ex_1")
    assert result.status == "budget_exhausted"
    assert result.steps == 3
    assert not result.valid


def test_budget_exhaustion_keeps_the_last_valid_draft(retriever):
    """A run that ran out of turns is still scored on the work it did."""
    agent = agent_for(
        [
            ("validate_record", {"record": VALID}),
            ("search_examples", {"query": "a"}),
            ("search_examples", {"query": "b"}),
        ],
        retriever,
        max_steps=3,
    )
    result = agent.run("text", "ex_1")
    assert result.status == "budget_exhausted"
    assert result.valid
    assert result.record == VALID


def test_an_invalid_draft_is_not_kept_as_the_fallback(retriever):
    agent = agent_for(
        [("validate_record", {"record": {"entity": "x"}})], retriever, max_steps=1
    )
    result = agent.run("text", "ex_1")
    assert not result.valid
    assert result.record["event_type"] == "other"


def test_model_error_is_caught(retriever):
    """ScriptedClient raises ModelError once its script runs out."""
    agent = agent_for([("search_examples", {"query": "a"})], retriever, max_steps=5)
    result = agent.run("text", "ex_1")
    assert result.status == "model_error"
    assert result.error


def test_single_step_budget_forces_an_immediate_answer(retriever):
    agent = agent_for([("finalize", {"record": VALID})], retriever, max_steps=1)
    assert agent.run("text", "ex_1").status == "finalized"


def test_transcript_alternates_action_and_observation(retriever):
    result = agent_for(
        [("search_examples", {"query": "a"}), ("finalize", {"record": VALID})],
        retriever,
    ).run("text", "ex_1")
    roles = [entry["role"] for entry in result.transcript]
    assert roles == ["input", "action", "observation", "action", "observation"]


def test_system_prompt_carries_the_tool_list(retriever):
    agent = agent_for([("finalize", {"record": VALID})], retriever)
    for tool in ("search_examples", "lookup_guideline", "validate_record", "finalize"):
        assert tool in agent.system_prompt
    assert "exact substring" in agent.system_prompt


def test_record_is_normalised_to_the_field_order(retriever):
    shuffled = dict(reversed(list(VALID.items())))
    result = agent_for([("finalize", {"record": shuffled})], retriever).run("t", "e")
    assert list(result.record) == list(VALID)
