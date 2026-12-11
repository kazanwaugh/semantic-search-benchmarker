"""Measure ranked retrieval against human-readable source evidence spans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, TypeAdapter

from .chunking import DocumentChunk, SourceDocument
from .indexer import ROOT
from .search import LABELS, SearchEngine


class Evidence(BaseModel):
    document: str
    quote: str = Field(min_length=12)


class EvaluationQuery(BaseModel):
    id: str
    category: Literal["exact", "conceptual"]
    query: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)


class ResolvedEvidence(BaseModel):
    document: str
    start: int
    end: int


class QueryScore(BaseModel):
    hit: float
    recall: float
    reciprocal_rank: float


def load_queries(path: Path = ROOT / "data/eval_queries.json") -> list[EvaluationQuery]:
    queries = TypeAdapter(list[EvaluationQuery]).validate_json(path.read_text(encoding="utf-8"))
    if not queries or len({q.id for q in queries}) != len(queries):
        raise ValueError("Queries must be nonempty and have unique IDs")
    return queries


def resolve_evidence(query: EvaluationQuery, documents: dict[str, SourceDocument]) -> list[ResolvedEvidence]:
    result = []
    for evidence in query.evidence:
        source = documents[evidence.document].text
        start = source.find(evidence.quote)
        if start < 0 or source.find(evidence.quote, start + 1) != -1:
            raise ValueError(f"{query.id}: evidence needs exactly one match in {evidence.document}")
        result.append(ResolvedEvidence(document=evidence.document, start=start, end=start + len(evidence.quote)))
    if len({(s.document, s.start, s.end) for s in result}) != len(result):
        raise ValueError(f"{query.id}: duplicate evidence spans")
    return result


def score_ranking(ranking: list[DocumentChunk], evidence: list[ResolvedEvidence], k: int) -> QueryScore:
    if not evidence or k < 1:
        raise ValueError("Expected at least one evidence span and a positive K")
    found: set[int] = set()
    first = 0
    for rank, chunk in enumerate(ranking[:k], 1):
        hits = {i for i, span in enumerate(evidence)
                if chunk.parent_doc == span.document and chunk.start <= span.start and chunk.end >= span.end}
        if hits and not first:
            first = rank
        found.update(hits)
    return QueryScore(hit=float(bool(found)), recall=len(found) / len(evidence),
                      reciprocal_rank=1 / first if first else 0.0)


def run_benchmark(
    engine: SearchEngine, queries: list[EvaluationQuery], ks: tuple[int, ...] = (3, 5, 10), repeats: int = 3
) -> dict:
    if not queries or not ks or min(ks) < 1 or repeats < 1:
        raise ValueError("Expected queries, positive cutoffs and at least one repeat")
    corpus = {doc.path: doc for doc in engine.documents}
    labels = {query.id: resolve_evidence(query, corpus) for query in queries}
    details, summary = [], []
    for method in LABELS:
        engine.search(queries[0].query, method, max(ks))  # Warmup is excluded.
        for query in queries:
            times = []
            for _ in range(repeats):
                start = perf_counter_ns()
                ranking = engine.search(query.query, method, max(ks))
                times.append((perf_counter_ns() - start) / 1_000_000)
            chunks = [result.chunk for result in ranking]
            scores = {str(k): score_ranking(chunks, labels[query.id], k).model_dump() for k in ks}
            details.append({"id": query.id, "category": query.category, "query": query.query,
                            "method": method, "scores": scores, "latency_samples_ms": times,
                            "expected_documents": sorted({span.document for span in labels[query.id]}),
                            "ranked": [{"document": c.parent_doc, "start_line": c.metadata["start_line"],
                                        "headers": c.metadata["headers"], "score": result.score}
                                       for result, c in zip(ranking, chunks, strict=True)]})
        method_details = [row for row in details if row["method"] == method]
        for category in ("all", "exact", "conceptual"):
            rows = [row for row in method_details if category == "all" or row["category"] == category]
            if not rows:
                continue
            times = [x for row in rows for x in row["latency_samples_ms"]]
            for k in ks:
                scores = [row["scores"][str(k)] for row in rows]
                summary.append({"method": method, "category": category, "k": k, "queries": len(rows),
                                "hit_rate": fmean(s["hit"] for s in scores),
                                "recall": fmean(s["recall"] for s in scores),
                                "mrr": fmean(s["reciprocal_rank"] for s in scores),
                                "mean_ms": fmean(times), "p50_ms": float(np.percentile(times, 50)),
                                "p95_ms": float(np.percentile(times, 95))})
    return {"cutoffs": list(ks), "repeats": repeats, "query_count": len(queries), "summary": summary,
            "queries": details, "documents": len(engine.documents),
            "chunk_counts": {k: len(v) for k, v in engine.chunk_sets.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/benchmark_results.json")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    report = run_benchmark(SearchEngine(), load_queries(), repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["summary"]:
        if row["k"] == 5 and row["category"] == "all":
            print(f"{LABELS[row['method']]:24} Hit@5 {row['hit_rate']:.3f} "
                  f"Recall@5 {row['recall']:.3f} MRR@5 {row['mrr']:.3f} p95 {row['p95_ms']:.2f} ms")


if __name__ == "__main__":
    main()
