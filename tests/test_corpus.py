import pytest

from dsagent.corpus import (
    assert_no_leakage,
    build_documents,
    load_guidelines,
    split_examples,
)


def test_dataset_loads(examples):
    assert len(examples) == 101
    assert all(e.text and e.label for e in examples)


def test_split_is_a_partition(examples, split):
    pool, golden = split
    assert len(pool) + len(golden) == len(examples)
    assert not ({e.example_id for e in pool} & {e.example_id for e in golden})


def test_split_is_deterministic(examples):
    first = [e.example_id for e in split_examples(examples)[1]]
    second = [e.example_id for e in split_examples(examples)[1]]
    assert first == second


def test_split_is_stable_when_rows_are_added(examples):
    """A new dataset row must not re-partition the existing rows.

    The regression baseline is only comparable across commits if the golden
    set is the same set of examples across those commits.
    """
    before = set(e.example_id for e in split_examples(examples)[1])
    extended = examples + [
        examples[0].__class__("ex_9999", "real", "new text", examples[0].label)
    ]
    after = set(e.example_id for e in split_examples(extended)[1])
    moved = before.symmetric_difference(after) - {"ex_9999"}
    # Only the stratum the new row joined may shift, and by at most one row.
    assert len(moved) <= 1, moved


def test_every_event_type_appears_on_both_sides(split):
    pool, golden = split
    pool_types = {e.label["event_type"] for e in pool}
    golden_types = {e.label["event_type"] for e in golden}
    assert pool_types == golden_types


@pytest.mark.parametrize("fraction", [0.2, 0.3, 0.5])
def test_holdout_fraction_is_respected(examples, fraction):
    _, golden = split_examples(examples, holdout_fraction=fraction)
    assert abs(len(golden) / len(examples) - fraction) < 0.1


def test_guidelines_split_per_field(guidelines):
    headings = [d.metadata["heading"] for d in guidelines]
    assert any("magnitude" in h for h in headings)
    assert any("direction" in h for h in headings)
    # No chunk should be a bare heading with no rule under it.
    assert all(len(d.text) > 40 for d in guidelines)


def test_indexed_documents_never_contain_the_gold_label(split):
    """Only the example text is embedded; the label rides in metadata."""
    pool, _ = split
    for document in build_documents(pool):
        assert document.text == next(
            e.text for e in pool if e.example_id == document.doc_id
        )
        assert "label" in document.metadata


def test_leakage_guard_catches_ids(examples, split):
    _, golden = split
    with pytest.raises(ValueError, match="held-out example"):
        assert_no_leakage(build_documents(examples), golden)


def test_leakage_guard_catches_duplicate_text(split):
    """A held-out text re-indexed under a new id leaks just as effectively."""
    pool, golden = split
    sneaky = golden[0].__class__("ex_copy", "real", golden[0].text, golden[0].label)
    with pytest.raises(ValueError, match="duplicate held-out text"):
        assert_no_leakage(build_documents(pool + [sneaky]), golden)


def test_clean_index_passes_the_guard(split):
    pool, golden = split
    assert_no_leakage(build_documents(pool, load_guidelines()), golden)
