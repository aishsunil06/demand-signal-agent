"""Vector stores behind one interface: in-memory for CI, Qdrant for real use.

``InMemoryVectorStore`` is an exact cosine search over a NumPy matrix. At this
corpus size (~100 documents) it is both faster and more accurate than an ANN
index, and it keeps the test suite free of a service dependency.

``QdrantVectorStore`` is the same contract against Qdrant. It exists because
the in-memory store stops being the right answer the moment the corpus grows
past what fits in a process, and because swapping the two is the cheapest way
to show the retrieval numbers do not move when the backend does — see
`tests/test_store.py`, which runs the identical assertions against both.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Document:
    """A retrievable unit of context."""

    doc_id: str
    text: str
    kind: str  # "example" | "guideline"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float


class VectorStore(Protocol):
    def upsert(self, documents: list[Document], vectors: np.ndarray) -> None: ...

    def search(
        self,
        vector: np.ndarray,
        limit: int,
        kind: str | None = None,
        exclude: Collection[str] | None = None,
    ) -> list[SearchHit]: ...

    def count(self) -> int: ...


class InMemoryVectorStore:
    """Exact cosine search. Vectors are assumed L2-normalised by the embedder."""

    def __init__(self) -> None:
        self._documents: list[Document] = []
        self._matrix: np.ndarray | None = None

    def upsert(self, documents: list[Document], vectors: np.ndarray) -> None:
        if len(documents) != vectors.shape[0]:
            raise ValueError(f"{len(documents)} documents but {vectors.shape[0]} vectors")
        if not documents:
            return
        self._documents.extend(documents)
        block = vectors.astype(np.float32)
        self._matrix = block if self._matrix is None else np.vstack([self._matrix, block])

    def search(
        self,
        vector: np.ndarray,
        limit: int,
        kind: str | None = None,
        exclude: Collection[str] | None = None,
    ) -> list[SearchHit]:
        if self._matrix is None or not self._documents:
            return []
        scores = self._matrix @ vector.astype(np.float32).ravel()

        candidates = list(range(len(self._documents)))
        if kind is not None:
            candidates = [i for i in candidates if self._documents[i].kind == kind]
        if exclude:
            excluded = set(exclude)
            candidates = [
                i for i in candidates if self._documents[i].doc_id not in excluded
            ]
        if not candidates:
            return []

        # argpartition would be the right call on a large corpus; at this size
        # a full sort is cheaper than the bookkeeping and keeps ties ordered by
        # insertion, which makes the eval reproducible.
        ranked = sorted(candidates, key=lambda i: (-float(scores[i]), i))
        return [
            SearchHit(document=self._documents[i], score=float(scores[i]))
            for i in ranked[:limit]
        ]

    def count(self) -> int:
        return len(self._documents)


class QdrantVectorStore:
    """The same contract backed by Qdrant (``docker compose up -d qdrant``)."""

    def __init__(
        self,
        collection: str = "demand_signal",
        url: str = "http://localhost:6333",
        dim: int = 384,
        recreate: bool = True,
    ) -> None:
        from qdrant_client import QdrantClient, models  # lazy: optional dependency

        self._models = models
        self._client = QdrantClient(url=url)
        self._collection = collection
        if recreate and self._client.collection_exists(collection):
            self._client.delete_collection(collection)
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=dim, distance=models.Distance.COSINE
                ),
            )

    def upsert(self, documents: list[Document], vectors: np.ndarray) -> None:
        if len(documents) != vectors.shape[0]:
            raise ValueError(f"{len(documents)} documents but {vectors.shape[0]} vectors")
        if not documents:
            return
        points = [
            self._models.PointStruct(
                # Qdrant ids must be int or UUID, so the human-readable doc_id
                # is derived into a stable UUID5 and also kept in the payload.
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc.doc_id)),
                vector=vectors[i].tolist(),
                payload={
                    "doc_id": doc.doc_id,
                    "text": doc.text,
                    "kind": doc.kind,
                    "metadata": doc.metadata,
                },
            )
            for i, doc in enumerate(documents)
        ]
        self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def search(
        self,
        vector: np.ndarray,
        limit: int,
        kind: str | None = None,
        exclude: Collection[str] | None = None,
    ) -> list[SearchHit]:
        must = []
        must_not = []
        if kind is not None:
            must.append(
                self._models.FieldCondition(
                    key="kind", match=self._models.MatchValue(value=kind)
                )
            )
        for doc_id in sorted(exclude or ()):
            must_not.append(
                self._models.FieldCondition(
                    key="doc_id", match=self._models.MatchValue(value=doc_id)
                )
            )
        query_filter = (
            self._models.Filter(must=must, must_not=must_not)
            if (must or must_not)
            else None
        )
        response = self._client.query_points(
            collection_name=self._collection,
            query=vector.astype(np.float32).ravel().tolist(),
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return [
            SearchHit(
                document=Document(
                    doc_id=point.payload["doc_id"],
                    text=point.payload["text"],
                    kind=point.payload["kind"],
                    metadata=point.payload.get("metadata") or {},
                ),
                score=float(point.score),
            )
            for point in response.points
        ]

    def count(self) -> int:
        return int(self._client.count(self._collection, exact=True).count)


def get_store(kind: str = "memory", **kwargs: Any) -> VectorStore:
    if kind == "memory":
        return InMemoryVectorStore()
    if kind == "qdrant":
        return QdrantVectorStore(**kwargs)
    raise ValueError(f"unknown store {kind!r}; expected 'memory' or 'qdrant'")
