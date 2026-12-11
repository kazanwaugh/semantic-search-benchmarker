"""Streamlit interface for live search and empirical evaluation."""
from __future__ import annotations

import html
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarker import load_queries, resolve_evidence, run_benchmark, score_ranking
from src.indexer import LEXICAL, MODEL, tokenize
from src.search import LABELS, SearchEngine, SearchResult

st.set_page_config(page_title="SearchWorkbench", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Building the FastAPI search indexes. The model downloads on first use.")
def get_engine() -> SearchEngine:
    return SearchEngine()


def result_card(result: SearchResult, query: str, relevant: bool = False) -> None:
    chunk = result.chunk
    headers = chunk.metadata["headers"]
    heading = " / ".join(headers) if headers else chunk.parent_doc
    score_name = "BM25 score" if result.method == "bm25" else "Cosine similarity"
    st.markdown(f"**{result.rank}. {heading.replace(chr(96), '')}**")
    if relevant:
        st.success("Contains labeled evidence")
    st.caption(f"{score_name} {result.score:.3f} · {chunk.parent_doc}, "
               f"lines {chunk.metadata['start_line']}–{chunk.metadata['end_line']}")
    terms = set(tokenize(query))
    first_hit = next((m.start() for m in LEXICAL.finditer(chunk.content) if m.group().lower() in terms), 0)
    begin = max(0, first_hit - 65)
    preview = chunk.content[begin:begin + 530]
    pieces, cursor = [], 0
    for match in LEXICAL.finditer(preview):
        pieces.append(html.escape(preview[cursor:match.start()]))
        word = html.escape(match.group())
        pieces.append(f"<mark>{word}</mark>" if match.group().lower() in terms else word)
        cursor = match.end()
    pieces.append(html.escape(preview[cursor:]))
    snippet = ("…" if begin else "") + "".join(pieces) + ("…" if begin + len(preview) < len(chunk.content) else "")
    st.markdown(f'<div style="white-space:pre-wrap;overflow-wrap:anywhere">{snippet}</div>', unsafe_allow_html=True)
    with st.expander(f"View full chunk {result.rank}"):
        st.text(chunk.content)
    st.divider()


def draw_search(engine: SearchEngine) -> None:
    examples = {
        "Exact identifier": "uvicorn --workers CLI option",
        "Conceptual query": "Let a browser app from a different web address call an API with approval",
        "Custom": "",
    }
    preset = st.radio("Example query", list(examples), horizontal=True)
    with st.form("search-form"):
        query = st.text_input("Search the FastAPI docs", value=examples[preset], key=f"query-{preset}")
        left, right = st.columns(2)
        k = left.slider("Top results (K)", 1, 10, 3)
        method = right.selectbox("Dense index", list(LABELS)[1:], format_func=LABELS.get, index=2)
        submit = st.form_submit_button("Search", type="primary")
    if not submit or not query.strip():
        return
    example = next((item for item in load_queries() if item.query == query), None)
    evidence = resolve_evidence(example, {doc.path: doc for doc in engine.documents}) if example else []
    left, right = st.columns(2, gap="large")
    for column, method_name in ((left, "bm25"), (right, method)):
        with column:
            st.subheader(LABELS[method_name])
            results = engine.search(query, method_name, k)
            if not results:
                st.info("No matching results.")
            for result in results:
                relevant = bool(evidence and score_ranking([result.chunk], evidence, 1).hit)
                result_card(result, query, relevant)


def draw_failures(report: dict, k: int, dense: str) -> None:
    by_key = {(row["id"], row["method"]): row for row in report["queries"]}
    outcomes = []
    for (qid, method), sparse in by_key.items():
        if method != "bm25":
            continue
        vector = by_key[qid, dense]
        s = sparse["scores"][str(k)]
        v = vector["scores"][str(k)]
        if s["reciprocal_rank"] == v["reciprocal_rank"] and s["recall"] == v["recall"]:
            continue
        s_rank = int(round(1 / s["reciprocal_rank"])) if s["reciprocal_rank"] else None
        v_rank = int(round(1 / v["reciprocal_rank"])) if v["reciprocal_rank"] else None
        winner = "BM25" if (s["reciprocal_rank"], s["recall"]) > (v["reciprocal_rank"], v["recall"]) else "Dense"
        behavior = (
            f"{winner} put labeled evidence higher. Check the titles and query vocabulary below."
            if s_rank and v_rank
            else f"{winner} retrieved labeled evidence within top {k}. The other engine missed it at this cutoff."
        )
        outcomes.append((sparse, vector, s_rank, v_rank, winner, behavior))
    if not outcomes:
        st.info("Both strategies tied on these queries at this cutoff.")
    for sparse, vector, s_rank, v_rank, winner, behavior in outcomes:
        with st.expander(f"{sparse['id']} · {winner} · {sparse['query']}"):
            st.write(behavior)
            st.caption(f"BM25 relevant rank {s_rank or 'miss'} · dense relevant rank {v_rank or 'miss'}")
            st.write("Expected source:", ", ".join(sparse["expected_documents"]))
            for row in (sparse, vector):
                top = row["ranked"][0] if row["ranked"] else None
                st.write(LABELS[row["method"]], "returned",
                         f"{top['document']} (line {top['start_line']}) first." if top else "no result.")
            if sparse["category"] == "exact":
                st.caption("Exact identifiers tend to favor direct token matching. Inspect the actual retrieved passages.")
            else:
                st.caption("Conceptual prompts can share fewer terms with the source. Inspect the actual retrieved passages.")


def draw_benchmark(engine: SearchEngine) -> None:
    queries = load_queries()
    st.write(f"**{len(queries)} labeled queries** across exact identifiers and paraphrased questions.")
    if st.button("Run Benchmark", type="primary"):
        with st.spinner("Comparing four indexes across the same questions…"):
            st.session_state["report"] = run_benchmark(engine, queries)
    report = st.session_state.get("report")
    if not report:
        st.caption("Results appear here after a run.")
        return
    st.caption(f"{report['documents']} source documents · {report['repeats']} timed searches per query and index")
    x, y, z = st.columns(3)
    k = x.selectbox("Cutoff", report["cutoffs"], index=1)
    category = y.selectbox("Query type", ["all", "exact", "conceptual"])
    comparison = z.selectbox("Dense index for failure review", list(LABELS)[1:], index=2, format_func=LABELS.get)
    cells = [row for row in report["summary"] if row["k"] == k and row["category"] == category]
    table = pd.DataFrame([{
        "Index": LABELS[row["method"]], "Hit rate": row["hit_rate"], "Recall": row["recall"], "MRR": row["mrr"],
        "Mean ms": row["mean_ms"], "P50 ms": row["p50_ms"], "P95 ms": row["p95_ms"]
    } for row in cells]).set_index("Index")
    st.dataframe(table.round(3), width="stretch")
    st.bar_chart(table[["Hit rate", "Recall", "MRR"]], width="stretch")
    st.subheader("Where the engines disagree")
    review = {**report, "queries": [row for row in report["queries"] if category == "all" or row["category"] == category]}
    draw_failures(review, k, comparison)


st.title("SearchWorkbench")
st.caption(f"FastAPI documentation · BM25 and FAISS · {MODEL.split('/')[-1]}")
mode = st.radio("Workspace", ["Live search", "Benchmark"], horizontal=True)
try:
    engine = get_engine()
except (OSError, RuntimeError, ValueError) as error:
    st.error(f"Index setup failed: {error}")
    st.info("Run `uv run --locked python -m src.indexer` to fetch and verify the local model, then reload.")
    st.stop()
if mode == "Live search":
    draw_search(engine)
else:
    draw_benchmark(engine)
