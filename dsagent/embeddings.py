"""Text embedders behind one interface, so retrieval quality is a swappable axis.

Two implementations ship:

``FastEmbedEmbedder``
    BAAI/bge-small-en-v1.5 through ONNX Runtime. Real sentence embeddings on
    CPU with no PyTorch dependency and no API key — about 130 MB of model, 384
    dimensions.

``HashingEmbedder``
    Deterministic character-n-gram hashing into the same vector space shape. It
    needs no model download and no network, which is what lets the full agent
    and eval run inside CI. It retrieves measurably worse than the neural
    embedder; that gap is reported by the eval rather than papered over.

The point of the interface is that `evals/run_eval.py --embedder` can measure
that gap instead of anyone having to argue about it.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_DIM = 384


class Embedder(Protocol):
    """Maps texts to L2-normalised row vectors of shape ``(len(texts), dim)``."""

    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # A zero vector stays zero rather than becoming NaN; cosine similarity
    # against it is then 0, which is the right answer for empty text.
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Hashed character 3-grams plus hashed words, L2-normalised.

    Deterministic across processes and platforms: it hashes with blake2b rather
    than Python's randomised ``hash()``, so an index built in one run matches a
    query embedded in another.
    """

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            lowered = text.lower()
            for word in re.findall(r"[a-z0-9']+", lowered):
                out[row, self._bucket(f"w:{word}")] += 1.0
                padded = f"  {word}  "
                for i in range(len(padded) - 2):
                    out[row, self._bucket(f"c:{padded[i : i + 3]}")] += 0.5
        return _normalise(out)


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 via fastembed (ONNX Runtime, CPU)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # imported lazily: heavy, optional

        self._model = TextEmbedding(model_name)
        self.name = model_name
        self.dim = DEFAULT_DIM

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        self.dim = vectors.shape[1]
        return _normalise(vectors)


def get_embedder(kind: str = "hashing") -> Embedder:
    """Build an embedder by name. ``hashing`` is the offline-safe default."""
    if kind == "hashing":
        return HashingEmbedder()
    if kind in ("fastembed", "bge", "neural"):
        return FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {kind!r}; expected 'hashing' or 'fastembed'")
