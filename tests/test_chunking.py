from src.chunking import FixedSizeChunker, SourceDocument, StructureAwareChunker, html_to_markdown
from src.indexer import MiniLM


def test_fixed_windows_keep_configured_overlap(embedder: MiniLM) -> None:
    doc = SourceDocument("sample.md", "# Search\n" + "cat green blue red " * 16 + "café")
    windows = FixedSizeChunker(embedder.tokenizer, 12, 4).split(doc)
    for left, right in zip(windows, windows[1:]):
        assert left.metadata["token_end"] - right.metadata["token_start"] == 4
        assert doc.text[right.start:left.end] == left.content[right.start-left.start:]
    assert windows[-1].content.endswith("café")


def test_markdown_fences_hold_internal_headers(embedder: MiniLM) -> None:
    text = "# API\n\n## Example\n````python\n# comment\n```\n### still code\n````\n## Notes\nA note.\n"
    chunks = StructureAwareChunker(embedder.tokenizer).split(SourceDocument("sample.md", text))
    assert len(chunks) == 3
    assert "### still code" in chunks[1].content
    assert chunks[1].metadata["headers"] == ["API", "Example"]
    assert chunks[2].metadata["headers"] == ["API", "Notes"]


def test_html_ingestion_preserves_content_and_drops_scripts() -> None:
    text = html_to_markdown("<h1>API</h1><script>deleted</script><p>Request body.</p><pre>x = 1\nprint(x)</pre>")
    assert text == "# API\n\nRequest body.\n\n```\nx = 1\nprint(x)\n```\n"
