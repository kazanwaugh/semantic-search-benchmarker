# SearchWorkbench

A technical-document search engine and retrieval benchmark for the FastAPI documentation. Compare a BM25 keyword baseline with three dense indexes using the same labeled questions.

## Architecture

```mermaid
flowchart TD
    A["FastAPI Markdown and HTML"] --> B["Fixed windows: 256 or 1,024 WordPieces"]
    A --> C["Header-aware sections with intact code fences"]
    B --> D["MiniLM + normalized FAISS HNSW vectors"]
    C --> D
    C --> E["BM25 with shared lexical tokenizer"]
    D --> F["Unified query engine"]
    E --> F
    F --> G["Side-by-side search and benchmark dashboard"]
    H["Manually selected source passages"] --> I["Hit Rate, Recall, MRR, latency"]
    F --> I
    I --> G
```

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync --locked
uv run --locked python -m src.indexer
uv run --locked streamlit run src/app.py
```

Open http://localhost:8501. First setup downloads about 91 MB of pinned MiniLM tokenizer and ONNX weights from Hugging Face. Downloads are verified with SHA-256 and cached in `.model-cache/`. No cloud API or key is needed. The next launch can work offline. Set `SEARCH_MODEL_DIR` to an alternate cache directory if needed.

### Containerized demo

Start Docker Desktop, then run:

```bash
docker compose up --build
```

Open http://localhost:8501. The named Docker volume retains the model between runs. The first search builds all four in-memory indexes. The container must have network access on its first run to fetch model assets. Once available, run the tests either locally or inside the container.

```bash
uv run --locked pytest -v
uv run --locked python -m src.benchmarker
docker compose exec searchworkbench uv run --locked pytest -v
```

## Corpus and evaluation

- `corpus/` contains **24 FastAPI documentation chapters**, about 29,000 words, pinned to FastAPI **0.115.12**. Representative inline examples were expanded and remaining snippet references link to their upstream source. See [upstream documentation](https://github.com/fastapi/fastapi/tree/0.115.12/docs/en/docs) and [LICENSE-FASTAPI](LICENSE-FASTAPI).
- `data/eval_queries.json` contains **22 manually labeled questions**, including 10 exact-identifier and 12 conceptual queries. Labels refer to unique source quotes within named documents. The evaluator resolves their character offsets and counts whether retrieved chunks cover those spans. Overlapping chunks cannot receive double credit for the same evidence.
- `src/chunking.py` supports Markdown and HTML. Fixed windows use MiniLM's WordPiece tokens with 32 or 128 tokens of overlap. Structure-aware chunks preserve heading hierarchy and fenced code. The fixed-length control can cross a fence. HTML is flattened into equivalent text with headings and preformatted code. Line numbers refer to normalized source text.
- `src/indexer.py` uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and FAISS HNSW with normalized inner products for cosine similarity. Long retrieval chunks are encoded in 254-token content windows plus model special tokens. The model pools window representations into a single chunk vector so the 1,024-token input does not silently lose its trailing text.
- BM25 uses the same structural chunks as dense structure-aware search. That pair compares retrieval methods on the same boundaries. The dense variants compare 256-, 1,024-token, and header-defined chunks.

## Measured benchmark

| Index | Chunks | Hit@5 | Recall@5 | MRR@5 | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (structure-aware) | 291 | 0.682 | 0.659 | 0.562 | 0.55 | 0.61 | 0.99 |
| Dense 256 tokens | 305 | 0.773 | 0.773 | 0.433 | 3.99 | 3.79 | 6.10 |
| Dense 1,024 tokens | 82 | 0.955 | 0.955 | 0.786 | 5.28 | 4.11 | 7.49 |
| Dense structure-aware | 291 | 0.818 | 0.818 | 0.530 | 4.13 | 3.92 | 5.67 |

Hit Rate@K records whether a query finds any labeled evidence. Recall@K counts the fraction of its labeled source spans that appear anywhere in the top K. MRR@K gives credit based on the position of the first match and zero for a miss. Latency is local end-to-end query time, including query embedding for dense search, excluding model startup, index building, UI rendering, and the warmup call. The runner requests top 10 once for each timed search, then scores K=3, 5, and 10 from that ranking. The same latency is therefore reported at all three cutoffs. Results vary across machines and runs.

The dense 1,024-token index gave the strongest overall ranking on this corpus at K=5, reaching 21 of the 22 questions. One explanation is that larger chunks preserve adjacent sections and offer more opportunities to cover a labeled passage in a single result. They also return more text per result. A follow-up benchmark should compare a fixed token budget as well as a fixed result count, and test a larger holdout set before choosing a production default.

BM25 answered exact queries efficiently. For the `uvicorn --workers CLI option` example, BM25 found the labeled explanation at rank 1 and the dense structural index missed that passage at K=3. On the browser cross-origin paraphrase, dense structural search found the labeled passage within its top 3 while BM25 missed it at that cutoff. This supports routing identifier-heavy searches to BM25 when latency matters and using dense retrieval when users describe a concept. One query does not establish a universal result.

Raw runs and per-query evidence ranks are in `data/benchmark_results.json`. Use the dashboard's benchmark panel to measure your own machine live.

## Audit and walkthrough

- [AI prompt and verification log](ai_prompt_log.md) documents the prompt, audit counterexamples, and production fixes. Run `uv run --locked python audit/baseline_excerpt.py` to see two ranking and scoring failures and a broken positional label.
- [Recording guide and Canvas submission template](RECORDING_GUIDE.md) gives the exact demo queries and steps for a 5–7 minute webcam walkthrough.
