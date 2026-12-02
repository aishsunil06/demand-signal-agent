import numpy as np
import pytest

from dsagent.embeddings import HashingEmbedder, get_embedder
from dsagent.store import Document, InMemoryVectorStore

DOCS = [
    Document("a", "Stanley tumblers are sold out at every Target", "example"),
    Document("b", "KitchenAid mixers are on backorder everywhere", "example"),
    Document("c", "Clear skies and mild temperatures all weekend", "example"),
    Document("g", "magnitude is categorical, not a percentage guess", "guideline"),
]


@pytest.fixture
def embedder():
    return HashingEmbedder()


def test_vectors_are_unit_length(embedder):
    vectors = embedder.encode([d.text for d in DOCS])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_empty_text_gives_a_zero_vector_not_nan(embedder):
    vector = embedder.encode([""])
    assert not np.isnan(vector).any()


def test_hashing_is_deterministic_across_instances():
    """Index and query happen in different processes; Python's hash() is salted."""
    a = HashingEmbedder().encode(["sold out everywhere"])
    b = HashingEmbedder().encode(["sold out everywhere"])
    assert np.allclose(a, b)


def test_related_text_scores_above_unrelated(embedder):
    vectors = embedder.encode([d.text for d in DOCS])
    shortage_pair = float(vectors[0] @ vectors[1])
    unrelated_pair = float(vectors[0] @ vectors[2])
    assert shortage_pair > unrelated_pair


def test_unknown_embedder_name_raises():
    with pytest.raises(ValueError, match="unknown embedder"):
        get_embedder("word2vec")


def test_store_search_ranks_by_similarity(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    hits = store.search(embedder.encode(["tumblers stockout at Target"])[0], limit=2)
    assert hits[0].document.doc_id == "a"
    assert hits[0].score >= hits[1].score


def test_store_kind_filter(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    hits = store.search(embedder.encode(["magnitude"])[0], limit=5, kind="guideline")
    assert [h.document.doc_id for h in hits] == ["g"]


def test_store_filter_with_no_matches_returns_empty(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    assert store.search(embedder.encode(["x"])[0], limit=5, kind="nonexistent") == []


def test_empty_store_returns_no_hits(embedder):
    assert InMemoryVectorStore().search(embedder.encode(["x"])[0], limit=3) == []


def test_upsert_length_mismatch_raises(embedder):
    store = InMemoryVectorStore()
    with pytest.raises(ValueError, match="documents but"):
        store.upsert(DOCS, embedder.encode(["only one"]))


def test_upsert_is_incremental(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS[:2], embedder.encode([d.text for d in DOCS[:2]]))
    store.upsert(DOCS[2:], embedder.encode([d.text for d in DOCS[2:]]))
    assert store.count() == 4
    hits = store.search(embedder.encode(["clear skies weekend"])[0], limit=1)
    assert hits[0].document.doc_id == "c"


def test_retriever_ignores_blank_queries(retriever):
    assert retriever.search("   ") == []


def test_retriever_limit_is_honoured(retriever):
    assert len(retriever.search("sold out", limit=3, kind="example")) == 3


def test_exclude_hides_a_document(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    query = embedder.encode(["tumblers stockout at Target"])[0]
    assert store.search(query, limit=1)[0].document.doc_id == "a"
    assert store.search(query, limit=1, exclude={"a"})[0].document.doc_id != "a"


def test_exclude_combines_with_the_kind_filter(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    hits = store.search(
        embedder.encode(["sold out"])[0], limit=5, kind="example", exclude={"a", "b"}
    )
    assert {h.document.doc_id for h in hits} == {"c"}


def test_excluding_everything_returns_nothing(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    ids = {d.doc_id for d in DOCS}
    assert store.search(embedder.encode(["x"])[0], limit=5, exclude=ids) == []


def test_empty_exclude_is_a_no_op(embedder):
    store = InMemoryVectorStore()
    store.upsert(DOCS, embedder.encode([d.text for d in DOCS]))
    query = embedder.encode(["sold out"])[0]
    assert store.search(query, 3) == store.search(query, 3, exclude=set())
