import pytest

from dsagent.corpus import build_documents, load_examples, load_guidelines, split_examples
from dsagent.embeddings import get_embedder
from dsagent.retrieval import Retriever
from dsagent.store import get_store


@pytest.fixture(scope="session")
def examples():
    return load_examples()


@pytest.fixture(scope="session")
def guidelines():
    return load_guidelines()


@pytest.fixture(scope="session")
def split(examples):
    return split_examples(examples)


@pytest.fixture
def retriever(split, guidelines):
    """A hashing/in-memory retriever — no model download, no service."""
    pool, golden = split
    r = Retriever(get_embedder("hashing"), get_store("memory"))
    r.index(build_documents(pool, guidelines), holdout=golden)
    return r
