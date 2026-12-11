# AI prompt and verification log

## Baseline prompt

> Build a modular Python 3.11+ search workbench for Markdown and HTML technical documentation. Use overlapping 256- and 1024-token windows and a heading-based chunker that preserves fenced code. Compare a BM25 index to normalized MiniLM vectors in FAISS. Return typed ranked results and compute Hit Rate@K, Recall@K, MRR@K, and latency. Use human-readable source evidence for labels, put the comparison in Streamlit, and verify retrieval and metric edge cases with pytest.

The initial requirements came from the Canvas assignment. The isolated executable draft in `audit/baseline_excerpt.py` captures naive baseline choices tested during the audit. It is separate from the final search engine.

## Audit findings

| Check | Reproduced problem | Corrected behavior |
| --- | --- | --- |
| Cosine score ordering | Sorting cosine **distance** descending ranked 0.91 ahead of 0.08. | Normalize vectors and use FAISS inner product. Larger normalized inner products then correctly mean higher cosine similarity. |
| MRR at cutoff | A relevant result at rank four got 0.25 with K=3. | Iterate over `ranking[:k]` and return 0 for a miss. |
| Ground truth under rechunking | A saved array position referred to a different passage when the chunk boundaries moved. | Resolve a unique source quote in a known document once for each query. Match each result's original source offsets against those spans. |
| BM25 query and corpus text | Raw casing or punctuation can split identifier matches across different tokens. Returning zero-evidence candidates also makes misses look like results. | Call the same `tokenize` function for both sides and rank only chunks with lexical overlap. Preserve underscores inside identifiers. |
| Fenced examples and model length | A heading-like comment inside a fence must stay in the example. The fixed window control still uses hard token boundaries. MiniLM would silently clip long input if encoded as one sequence. | Structure-aware parsing tracks fence character and width. The fixed control keeps exact overlap, and the UI renders its text literally. Dense embeddings pool across all model-sized windows of each document chunk. |

```diff
- sorted(distance_pairs, key=lambda item: item[1], reverse=True)
+ faiss.IndexHNSWFlat(dimension, 24, faiss.METRIC_INNER_PRODUCT)
+ index.add(normalize_rows(vectors))

- enumerate(retrieved, 1)
+ enumerate(ranking[:k], 1)

- chunks[target_position]
+ chunk.parent_doc == span.document and chunk.start <= span.start and chunk.end >= span.end
```

The production code is in `src/indexer.py` and `src/benchmarker.py`. Run `uv run --locked python audit/baseline_excerpt.py` to show the counterexamples. Run `uv run --locked pytest -v` to verify the corrected behavior.
