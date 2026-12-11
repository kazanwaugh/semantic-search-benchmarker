"""Load source documents and create token or header-based search chunks."""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pydantic import BaseModel
from tokenizers import Tokenizer

HEAD = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class SourceDocument:
    path: str
    text: str


class DocumentChunk(BaseModel):
    chunk_id: str
    parent_doc: str
    content: str
    metadata: dict[str, int | str | list[str]]

    @property
    def start(self) -> int:
        return int(self.metadata["start_char"])

    @property
    def end(self) -> int:
        return int(self.metadata["end_char"])


def html_to_markdown(html: str) -> str:
    """Preserve recognizable headings, paragraphs and code in HTML inputs."""
    soup = BeautifulSoup(html, "html.parser")
    for unwanted in soup.find_all(["script", "style", "nav"]):
        unwanted.decompose()
    blocks: list[str] = []
    for node in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "li", "td", "th"]):
        if node.find_parent(["pre", "p", "li", "td", "th"]):
            continue
        text = node.get_text() if node.name == "pre" else node.get_text(" ", strip=True)
        if node.name == "pre":
            fence = "`" * (max([2, *(len(run) for run in re.findall(r"`+", text))]) + 1)
            blocks.append(f"{fence}\n{text.rstrip()}\n{fence}")
        elif node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            blocks.append(f"{'#' * int(node.name[1])} {text}")
        elif text:
            blocks.append(text)
    return "\n\n".join(blocks) + "\n" if blocks else soup.get_text(" ", strip=True)


def load_corpus(root: Path) -> list[SourceDocument]:
    documents = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".md", ".html", ".htm"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() != ".md":
            text = html_to_markdown(text)
        if text.strip():
            documents.append(SourceDocument(path.relative_to(root).as_posix(), text))
    if not documents:
        raise ValueError(f"No Markdown or HTML documents in {root}")
    return documents


def header_positions(text: str) -> list[tuple[int, list[str]]]:
    """Track real Markdown headers and keep heading-like text in fences as code."""
    headers: list[tuple[int, list[str]]] = []
    hierarchy: list[tuple[int, str]] = []
    opener: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        fence = FENCE.match(line)
        if fence and opener is None:
            opener = fence[1]
        elif fence and opener and fence[1][0] == opener[0] and len(fence[1]) >= len(opener) and not fence[2].strip():
            opener = None
        elif opener is None and (header := HEAD.match(line)):
            level = len(header[1])
            hierarchy = [(l, t) for l, t in hierarchy if l < level]
            hierarchy.append((level, header[2].strip()))
            headers.append((offset, [title for _, title in hierarchy]))
        offset += len(line)
    return headers


def make_chunk(
    document: SourceDocument, strategy: str, start: int, end: int, headers: list[str], count: int, **extra: int
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{strategy}:{document.path}:{start}-{end}",
        parent_doc=document.path,
        content=document.text[start:end],
        metadata={
            "headers": headers,
            "start_char": start,
            "end_char": end,
            "start_line": document.text.count("\n", 0, start) + 1,
            "end_line": document.text.count("\n", 0, max(start, end - 1)) + 1,
            "token_count": count,
            **extra,
        },
    )


class FixedSizeChunker:
    def __init__(self, tokenizer: Tokenizer, chunk_size: int, chunk_overlap: int) -> None:
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Overlap must be nonnegative and smaller than chunk size")
        self.tokenizer, self.size, self.overlap = tokenizer, chunk_size, chunk_overlap

    def split(self, document: SourceDocument) -> list[DocumentChunk]:
        tokens = self.tokenizer.encode(document.text, add_special_tokens=False)
        headers = header_positions(document.text)
        starts = [position for position, _ in headers]
        result = []
        for first in range(0, len(tokens.ids), self.size - self.overlap):
            last = min(first + self.size, len(tokens.ids))
            start = tokens.offsets[first][0] if first else 0
            end = tokens.offsets[last][0] if last < len(tokens.ids) else len(document.text)
            parent = bisect_right(starts, start) - 1
            result.append(make_chunk(document, f"fixed-{self.size}", start, end,
                                     headers[parent][1] if parent >= 0 else [], last - first,
                                     token_start=first, token_end=last))
            if last == len(tokens.ids):
                break
        return result


class StructureAwareChunker:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def split(self, document: SourceDocument) -> list[DocumentChunk]:
        headings = header_positions(document.text)
        if not headings or headings[0][0] > 0:
            headings.insert(0, (0, []))
        chunks = []
        for i, (start, path) in enumerate(headings):
            end = headings[i + 1][0] if i + 1 < len(headings) else len(document.text)
            content = document.text[start:end]
            if content.strip():
                tokens = self.tokenizer.encode(content, add_special_tokens=False).ids
                chunks.append(make_chunk(document, "structure", start, end, path, len(tokens)))
        return chunks
