import numpy as np

from src.chunking import DocumentChunk
from src.indexer import KeywordIndex, MiniLM, VectorIndex, tokenize


def chunk(key: str, text: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=key, parent_doc=key, content=text, metadata={})


def test_rare_identifier_beats_other_results() -> None:
    index = KeywordIndex([chunk("a", "Enable CUSTOM_CONFIG_FLAG_XYZ."), chunk("b", "Generic help")])
    assert index.ranked("custom_CONFIG_flag_XYZ!", 2)[0][0].chunk_id == "a"
    assert not index.ranked("absent", 2)


def test_minilm_finds_paraphrase_with_no_exact_tokens(embedder: MiniLM) -> None:
    query = "sleepy feline"
    chunks = [chunk("cat", "A cat naps on the sofa."), chunk("db", "The database stores orders."),
              chunk("bread", "Bake bread using rye flour."), chunk("flight", "Jet planes cross the ocean.")]
    assert not (set(tokenize(query)) & set(tokenize(chunks[0].content)))
    assert KeywordIndex(chunks).ranked(query, 2) == []
    vector_index = VectorIndex(chunks, embedder.encode([c.content for c in chunks]))
    matches = vector_index.ranked(embedder.encode([query])[0], 2)
    assert matches[0][0].chunk_id == "cat"


def test_normalized_cosine_is_ranked_highest_first() -> None:
    chunks = [chunk("best", "first"), chunk("far", "second"), chunk("opposed", "third")]
    vector = VectorIndex(chunks, np.array([[8, 0], [2, 2], [-2, 0]], dtype=float))
    results = vector.ranked(np.array([7, 0]), 3)
    assert [r[0].chunk_id for r in results] == ["best", "far", "opposed"]
    assert np.isclose(results[0][1], 1)
