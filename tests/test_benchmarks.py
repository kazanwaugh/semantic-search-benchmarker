from pathlib import Path

from src.benchmarker import load_queries, resolve_evidence, score_ranking, ResolvedEvidence
from src.chunking import DocumentChunk, SourceDocument, load_corpus


def source_chunk(key: str, start: int, end: int) -> DocumentChunk:
    return DocumentChunk(chunk_id=key, parent_doc="doc", content="", metadata={"start_char": start, "end_char": end})


def test_hit_recall_and_mrr_ignore_misses_outside_k() -> None:
    ranked = [source_chunk("other", 0, 10), source_chunk("part", 20, 40), source_chunk("both", 20, 80)]
    labels = [ResolvedEvidence(document="doc", start=23, end=25), ResolvedEvidence(document="doc", start=60, end=70)]
    assert score_ranking(ranked, labels, 1).model_dump() == {"hit": 0, "recall": 0, "reciprocal_rank": 0}
    assert score_ranking(ranked, labels, 2).model_dump() == {"hit": 1, "recall": .5, "reciprocal_rank": .5}
    assert score_ranking(ranked, labels, 3).recall == 1


def test_duplicate_overlaps_count_once() -> None:
    labels = [ResolvedEvidence(document="doc", start=23, end=25), ResolvedEvidence(document="doc", start=80, end=90)]
    result = score_ranking([source_chunk("a", 20, 40), source_chunk("b", 22, 48)], labels, 5)
    assert result.hit == 1
    assert result.recall == .5
    assert result.reciprocal_rank == 1


def test_labels_are_unique_source_spans() -> None:
    docs = {doc.path: doc for doc in load_corpus(Path("corpus"))}
    queries = load_queries()
    assert len(queries) >= 15
    for query in queries:
        assert resolve_evidence(query, docs)
