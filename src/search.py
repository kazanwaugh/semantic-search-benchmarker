"""Unified search API with a stable result schema."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from .chunking import DocumentChunk, FixedSizeChunker, StructureAwareChunker, load_corpus
from .indexer import KeywordIndex, MiniLM, ROOT, VectorIndex

LABELS = {
    "bm25": "BM25 · structure",
    "dense-256": "Dense · 256 tokens",
    "dense-1024": "Dense · 1024 tokens",
    "dense-structure": "Dense · structure",
}


class SearchResult(BaseModel):
    rank: int
    method: str
    score: float
    chunk: DocumentChunk


class SearchEngine:
    def __init__(self, corpus: Path = ROOT / "corpus", embedder: MiniLM | None = None) -> None:
        self.documents = load_corpus(corpus)
        self.embedder = embedder or MiniLM()
        tokenizer = self.embedder.tokenizer
        self.chunk_sets = {
            name: [chunk for doc in self.documents for chunk in chunker.split(doc)]
            for name, chunker in (
                ("dense-256", FixedSizeChunker(tokenizer, 256, 32)),
                ("dense-1024", FixedSizeChunker(tokenizer, 1024, 128)),
                ("dense-structure", StructureAwareChunker(tokenizer)),
            )
        }
        self.keyword = KeywordIndex(self.chunk_sets["dense-structure"])
        self.vectors = {
            method: VectorIndex(chunks, self.embedder.encode([c.content for c in chunks]))
            for method, chunks in self.chunk_sets.items()
        }

    def search(self, query: str, method: str, k: int) -> list[SearchResult]:
        if not query.strip() or k < 1:
            return []
        if method == "bm25":
            matches = self.keyword.ranked(query, k)
        else:
            matches = self.vectors[method].ranked(self.embedder.encode([query])[0], k)
        return [SearchResult(rank=i, method=method, score=score, chunk=chunk)
                for i, (chunk, score) in enumerate(matches, 1)]
