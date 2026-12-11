import pytest

from src.indexer import MiniLM


@pytest.fixture(scope="session")
def embedder() -> MiniLM:
    return MiniLM()
