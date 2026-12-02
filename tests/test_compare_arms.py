import json

import pytest

from evals.compare_arms import compare, mcnemar_exact

GOLD = {
    "entity": "espresso machines",
    "event_type": "shortage",
    "direction": "increase",
    "magnitude": "high",
    "numeric_magnitude": None,
    "evidence_span": "out of stock",
}
TEXT = "espresso machines are out of stock"


def report(path, label, correct_ids, all_ids):
    runs = []
    for example_id in all_ids:
        record = (
            dict(GOLD) if example_id in correct_ids else {**GOLD, "event_type": "trend"}
        )
        runs.append(
            {"example_id": example_id, "text": TEXT, "gold": GOLD, "record": record}
        )
    path.write_text(json.dumps({"config": {"ablation": label}, "runs": runs}))
    return path


def test_no_difference_gives_p_of_one(tmp_path):
    ids = [f"ex_{i}" for i in range(10)]
    a = report(tmp_path / "a.json", "full", set(ids), ids)
    b = report(tmp_path / "b.json", "single-shot", set(ids), ids)
    result = compare(a, b)
    row = next(r for r in result["outcomes"] if r["outcome"] == "event_type")
    assert row["discordant"] == 0
    assert row["p_value"] == 1.0


def test_a_clearly_better_is_significant(tmp_path):
    ids = [f"ex_{i}" for i in range(12)]
    a = report(tmp_path / "a.json", "full", set(ids), ids)
    b = report(tmp_path / "b.json", "single-shot", set(), ids)
    row = next(r for r in compare(a, b)["outcomes"] if r["outcome"] == "event_type")
    assert row["a_only"] == 12 and row["b_only"] == 0
    assert row["p_value"] < 0.01


def test_concordant_examples_do_not_affect_the_p_value(tmp_path):
    """Examples both arms get right carry no evidence either way."""
    few = [f"ex_{i}" for i in range(4)]
    many = [f"ex_{i}" for i in range(40)]
    a_few = report(tmp_path / "a1.json", "full", set(few), few)
    b_few = report(tmp_path / "b1.json", "alt", {"ex_0"}, few)
    # Same 3-vs-0 discordant split, padded with examples both get right.
    a_many = report(tmp_path / "a2.json", "full", set(many), many)
    b_many = report(
        tmp_path / "b2.json", "alt", set(many) - {"ex_1", "ex_2", "ex_3"}, many
    )
    p_few = next(
        r for r in compare(a_few, b_few)["outcomes"] if r["outcome"] == "event_type"
    )
    p_many = next(
        r for r in compare(a_many, b_many)["outcomes"] if r["outcome"] == "event_type"
    )
    assert p_few["p_value"] == pytest.approx(p_many["p_value"])


def test_only_shared_examples_are_compared(tmp_path):
    a = report(tmp_path / "a.json", "full", {"ex_0"}, ["ex_0", "ex_1"])
    b = report(tmp_path / "b.json", "alt", {"ex_0"}, ["ex_0", "ex_2"])
    assert compare(a, b)["n"] == 1


def test_disjoint_reports_raise(tmp_path):
    a = report(tmp_path / "a.json", "full", {"ex_0"}, ["ex_0"])
    b = report(tmp_path / "b.json", "alt", {"ex_9"}, ["ex_9"])
    with pytest.raises(ValueError, match="share no examples"):
        compare(a, b)


@pytest.mark.parametrize("wins_a,wins_b", [(0, 0), (1, 1), (5, 5), (3, 7), (20, 20)])
def test_symmetric_splits_are_not_significant(wins_a, wins_b):
    assert mcnemar_exact(wins_a, wins_b) > 0.05


def test_p_value_is_symmetric():
    assert mcnemar_exact(7, 2) == mcnemar_exact(2, 7)


def test_p_value_never_exceeds_one():
    for a in range(6):
        for b in range(6):
            assert 0.0 <= mcnemar_exact(a, b) <= 1.0
