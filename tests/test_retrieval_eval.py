from evals.retrieval_eval import evaluate_retrieval


def test_metrics_are_in_range(retriever, split):
    _, golden = split
    metrics = evaluate_retrieval(retriever, golden)
    for key, value in metrics.items():
        if key == "n_queries":
            continue
        assert 0.0 <= value <= 1.0, (key, value)


def test_recall_is_monotonic_in_k(retriever, split):
    _, golden = split
    metrics = evaluate_retrieval(retriever, golden)
    assert (
        metrics["label_recall@1"]
        <= metrics["label_recall@3"]
        <= metrics["label_recall@5"]
    )


def test_top1_agreement_equals_recall_at_1(retriever, split):
    _, golden = split
    metrics = evaluate_retrieval(retriever, golden)
    assert metrics["top1_agreement"] == metrics["label_recall@1"]


def test_retrieval_beats_chance(retriever, split):
    """Seven event types, so chance top-1 agreement is about 0.14."""
    _, golden = split
    metrics = evaluate_retrieval(retriever, golden)
    assert metrics["top1_agreement"] > 0.25


def test_guidelines_are_always_reachable(retriever, split):
    _, golden = split
    assert evaluate_retrieval(retriever, golden)["guideline_hit_rate"] == 1.0


def test_results_are_deterministic(retriever, split):
    _, golden = split
    assert evaluate_retrieval(retriever, golden) == evaluate_retrieval(retriever, golden)


def test_leave_one_out_never_retrieves_the_query_itself(examples, guidelines):
    """With every example indexed, self-retrieval would make recall@1 ~1.0."""
    from dsagent.corpus import build_documents
    from dsagent.embeddings import get_embedder
    from dsagent.retrieval import Retriever
    from dsagent.store import get_store

    loo = Retriever(get_embedder("hashing"), get_store("memory"))
    loo.index(build_documents(examples, guidelines))

    for example in examples[:20]:
        hits = loo.search(
            example.text, limit=5, kind="example", exclude={example.example_id}
        )
        assert all(hit.document.doc_id != example.example_id for hit in hits)

    metrics = evaluate_retrieval(loo, examples)
    assert metrics["n_queries"] == len(examples)
    assert metrics["label_recall@1"] < 0.95, "self-retrieval is leaking"
