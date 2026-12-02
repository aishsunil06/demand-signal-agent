from dsagent.tools import ToolBox, render_tool_prompt, tool_specifications


def test_specs_and_handlers_agree(retriever):
    """The prompt is generated from the specs, so a drift here is a silent bug."""
    toolbox = ToolBox(retriever)
    assert {s["name"] for s in tool_specifications()} == set(toolbox.handlers())


def test_prompt_names_every_tool_and_vocabulary(retriever):
    prompt = render_tool_prompt()
    for spec in tool_specifications():
        assert spec["name"] in prompt
    for token in ("explicit_numeric", "product_launch", "unclear"):
        assert token in prompt


def test_search_examples_returns_labels(retriever):
    result = ToolBox(retriever).call(
        "search_examples", {"query": "sold out at every store"}
    )
    assert result["results"]
    assert "label" in result["results"][0]
    assert "event_type" in result["results"][0]["label"]


def test_search_examples_only_returns_examples(retriever):
    result = ToolBox(retriever).call("search_examples", {"query": "magnitude rule"})
    assert all("heading" not in hit for hit in result["results"])


def test_lookup_guideline_finds_the_right_field_rule(retriever):
    result = ToolBox(retriever).call(
        "lookup_guideline", {"topic": "how do I choose magnitude"}
    )
    assert "magnitude" in result["results"][0]["heading"]


def test_limit_is_clamped(retriever):
    result = ToolBox(retriever).call(
        "search_examples", {"query": "sold out", "limit": 999}
    )
    assert len(result["results"]) <= 6


def test_garbage_limit_falls_back_to_the_default(retriever):
    result = ToolBox(retriever).call(
        "search_examples", {"query": "sold out", "limit": "lots"}
    )
    assert len(result["results"]) == 3


def test_missing_query_is_an_error_not_an_exception(retriever):
    assert "error" in ToolBox(retriever).call("search_examples", {})
    assert "error" in ToolBox(retriever).call("lookup_guideline", {"topic": "  "})


def test_unknown_tool_lists_the_real_ones(retriever):
    result = ToolBox(retriever).call("web_search", {})
    assert "error" in result
    assert "finalize" in result["available"]


def test_arguments_as_a_json_string_are_parsed(retriever):
    """Some models hand back the argument object as a string."""
    result = ToolBox(retriever).call("search_examples", '{"query": "sold out"}')
    assert result["results"]


def test_unparseable_argument_string_is_an_error(retriever):
    assert "error" in ToolBox(retriever).call("search_examples", "query=sold out")


def test_non_object_arguments_are_an_error(retriever):
    assert "error" in ToolBox(retriever).call("finalize", ["a", "b"])


def test_finalize_rejects_an_invalid_record_and_explains(retriever):
    result = ToolBox(retriever).call("finalize", {"record": {"entity": "x"}})
    assert result["accepted"] is False
    assert result["problems"]
    assert "finalize again" in result["hint"]


def test_finalize_accepts_a_valid_record(retriever):
    record = {
        "entity": "espresso machines",
        "event_type": "shortage",
        "direction": "increase",
        "magnitude": "high",
        "numeric_magnitude": None,
        "evidence_span": "out of stock",
    }
    result = ToolBox(retriever).call("finalize", {"record": record})
    assert result["accepted"] is True
    assert result["record"] == record


def test_call_counts_are_recorded(retriever):
    toolbox = ToolBox(retriever)
    toolbox.call("search_examples", {"query": "a"})
    toolbox.call("search_examples", {"query": "b"})
    toolbox.call("validate_record", {"record": {}})
    assert toolbox.call_counts == {"search_examples": 2, "validate_record": 1}


def test_unknown_tool_is_not_counted(retriever):
    toolbox = ToolBox(retriever)
    toolbox.call("nope", {})
    assert toolbox.call_counts == {}


def test_toolbox_exclusion_hides_the_example_from_its_own_search(retriever, split):
    """Leave-one-out: the agent must not retrieve the row it is extracting."""
    pool, _ = split
    target = pool[0]
    unrestricted = ToolBox(retriever)
    hits = unrestricted.call("search_examples", {"query": target.text})["results"]
    assert any(hit["text"] == target.text for hit in hits)

    restricted = ToolBox(retriever, exclude_ids=frozenset({target.example_id}))
    hits = restricted.call("search_examples", {"query": target.text})["results"]
    assert all(hit["text"] != target.text for hit in hits)


def test_exclusion_does_not_affect_guideline_lookup(retriever, split):
    pool, _ = split
    restricted = ToolBox(retriever, exclude_ids=frozenset({pool[0].example_id}))
    assert restricted.call("lookup_guideline", {"topic": "magnitude"})["results"]
