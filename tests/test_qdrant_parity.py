"""The two stores must agree. Skipped unless Qdrant is reachable.

This is the test that makes `--store qdrant` a claim rather than an
aspiration: the same documents, the same query, the same ranking.
"""

import numpy as np
import pytest

from dsagent.embeddings import HashingEmbedder
from dsagent.store import Document, InMemoryVectorStore, QdrantVectorStore

pytestmark = pytest.mark.qdrant

DOCS = [
    Document("a", "Stanley tumblers are sold out at every Target", "example", {"n": 1}),
    Document("b", "KitchenAid mixers are on backorder everywhere", "example", {"n": 2}),
    Document("c", "Clear skies and mild temperatures all weekend", "example", {"n": 3}),
    Document("d", "Half off all winter coats this weekend only", "example", {"n": 4}),
    Document("g", "magnitude is categorical, not a percentage guess", "guideline", {}),
]


@pytest.fixture(scope="module")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="module")
def vectors(embedder):
    return embedder.encode([d.text for d in DOCS])


@pytest.fixture(scope="module")
def memory_store(vectors):
    store = InMemoryVectorStore()
    store.upsert(DOCS, vectors)
    return store


@pytest.fixture(scope="module")
def qdrant_store(vectors, embedder):
    try:
        store = QdrantVectorStore(
            collection="parity_test", dim=embedder.dim, recreate=True
        )
    except Exception as exc:  # noqa: BLE001 - any connection failure means skip
        pytest.skip(f"Qdrant not reachable: {exc}")
    store.upsert(DOCS, vectors)
    return store


def test_counts_match(memory_store, qdrant_store):
    assert memory_store.count() == qdrant_store.count() == len(DOCS)


@pytest.mark.parametrize(
    "query",
    [
        "tumblers stockout at Target",
        "mixer backorder",
        "weekend discount on coats",
        "sunny weather",
    ],
)
def test_ranking_matches(memory_store, qdrant_store, embedder, query):
    vector = embedder.encode([query])[0]
    mine = [h.document.doc_id for h in memory_store.search(vector, limit=3)]
    theirs = [h.document.doc_id for h in qdrant_store.search(vector, limit=3)]
    assert mine == theirs


def test_scores_match(memory_store, qdrant_store, embedder):
    vector = embedder.encode(["tumblers stockout"])[0]
    mine = [h.score for h in memory_store.search(vector, limit=3)]
    theirs = [h.score for h in qdrant_store.search(vector, limit=3)]
    assert np.allclose(mine, theirs, atol=1e-5)


def test_kind_filter_matches(memory_store, qdrant_store, embedder):
    vector = embedder.encode(["magnitude"])[0]
    mine = [h.document.doc_id for h in memory_store.search(vector, 5, kind="guideline")]
    theirs = [h.document.doc_id for h in qdrant_store.search(vector, 5, kind="guideline")]
    assert mine == theirs == ["g"]


def test_metadata_survives_the_round_trip(qdrant_store, embedder):
    """Qdrant ids must be int or UUID, so doc_id and metadata ride in payload."""
    hit = qdrant_store.search(embedder.encode(["tumblers"])[0], limit=1)[0]
    assert hit.document.doc_id == "a"
    assert hit.document.metadata == {"n": 1}
