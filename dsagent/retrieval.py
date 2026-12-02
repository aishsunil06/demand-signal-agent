"""Indexing and search, wiring an embedder to a store behind one object.

This is also where the leakage invariant is enforced: `Retriever.index` will
not build an index over documents that overlap the held-out set.
"""

from __future__ import annotations

from collections.abc import Collection

from dsagent.corpus import Example, assert_no_leakage
from dsagent.embeddings import Embedder
from dsagent.store import Document, SearchHit, VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def index(
        self, documents: list[Document], holdout: list[Example] | None = None
    ) -> int:
        """Embed and upsert ``documents``, refusing to index held-out text."""
        if holdout is not None:
            assert_no_leakage(documents, holdout)
        if not documents:
            return 0
        vectors = self.embedder.encode([doc.text for doc in documents])
        self.store.upsert(documents, vectors)
        return self.store.count()

    def search(
        self,
        query: str,
        limit: int = 4,
        kind: str | None = None,
        exclude: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Search the index, optionally hiding specific documents.

        ``exclude`` is what makes leave-one-out evaluation possible from a
        single index: the query example is hidden at search time rather than
        the index being rebuilt 101 times.
        """
        if not query.strip():
            return []
        vector = self.embedder.encode([query])[0]
        return self.store.search(vector, limit=limit, kind=kind, exclude=exclude)
