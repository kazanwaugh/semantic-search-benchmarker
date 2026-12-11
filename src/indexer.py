"""Local MiniLM embeddings, FAISS cosine search, and the BM25 baseline."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import faiss
import numpy as np
import onnxruntime as ort
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from .chunking import DocumentChunk

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ASSETS = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}
ROOT = Path(__file__).resolve().parents[1]
LEXICAL = re.compile(r"[^\W_]+(?:_[^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Use one tokenizer for indexing, querying and matching highlights."""
    return [match.group().lower() for match in LEXICAL.finditer(text)]


def asset_dir() -> Path:
    return Path(os.environ.get("SEARCH_MODEL_DIR", str(ROOT / ".model-cache")))


def ensure_assets(directory: Path) -> None:
    """Fetch exact model bytes on first use and validate integrity."""
    directory.mkdir(parents=True, exist_ok=True)
    for remote, checksum in ASSETS.items():
        final = directory / Path(remote).name
        if final.is_file():
            with final.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() == checksum:
                    continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}"
        with NamedTemporaryFile(dir=directory, prefix=".download-", delete=False) as temporary:
            name = Path(temporary.name)
            try:
                with urlopen(url, timeout=90) as response:
                    while data := response.read(1024 * 1024):
                        temporary.write(data)
                temporary.flush()
                with name.open("rb") as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != checksum:
                        raise ValueError(f"Checksum mismatch for {remote}")
                temporary.close()
                name.replace(final)
            finally:
                name.unlink(missing_ok=True)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    rows = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Cosine search requires finite, nonzero vectors")
    return np.ascontiguousarray(rows / norms, dtype=np.float32)


class MiniLM:
    """Use the model's ONNX weights and pool all windows of long inputs."""

    def __init__(self, directory: Path | None = None) -> None:
        directory = directory or asset_dir()
        ensure_assets(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.cls = self.tokenizer.token_to_id("[CLS]")
        self.sep = self.tokenizer.token_to_id("[SEP]")
        self.pad = self.tokenizer.token_to_id("[PAD]")
        if None in (self.cls, self.sep, self.pad):
            raise ValueError("The model tokenizer is missing required special tokens")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("At least one text is required")
        windows: list[tuple[int, list[int]]] = []
        for i, item in enumerate(self.tokenizer.encode_batch(texts, add_special_tokens=False)):
            ids = item.ids
            for offset in range(0, max(1, len(ids)), 254):
                windows.append((i, [self.cls, *ids[offset:offset + 254], self.sep]))
        pooled = np.zeros((len(texts), 384), dtype=np.float32)
        for begin in range(0, len(windows), 24):
            batch = windows[begin:begin + 24]
            width = max(len(ids) for _, ids in batch)
            token_ids = np.full((len(batch), width), self.pad, dtype=np.int64)
            mask = np.zeros_like(token_ids)
            for i, (_, ids) in enumerate(batch):
                token_ids[i, :len(ids)] = ids
                mask[i, :len(ids)] = 1
            hidden = self.session.run(None, {
                "input_ids": token_ids, "attention_mask": mask, "token_type_ids": np.zeros_like(token_ids)
            })[0]
            sums = (hidden * mask[:, :, None]).sum(axis=1)
            for (owner, _), contribution in zip(batch, sums, strict=True):
                pooled[owner] += contribution
        return normalize_rows(pooled)


class KeywordIndex:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        tokens = [tokenize(chunk.content) for chunk in chunks]
        self.term_sets = [set(row) for row in tokens]
        self.index = BM25Okapi(tokens)

    def ranked(self, query: str, k: int) -> list[tuple[DocumentChunk, float]]:
        terms = tokenize(query)
        if not terms or k < 1:
            return []
        term_set = set(terms)
        scores = self.index.get_scores(terms)
        matching = [i for i, terms_in_chunk in enumerate(self.term_sets) if term_set & terms_in_chunk]
        matching.sort(key=lambda i: (-scores[i], self.chunks[i].chunk_id))
        return [(self.chunks[i], float(scores[i])) for i in matching[:k]]


class VectorIndex:
    def __init__(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors) or not chunks:
            raise ValueError("Expected one embedding per chunk")
        self.chunks = chunks
        self.index = faiss.IndexHNSWFlat(vectors.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 80
        self.index.hnsw.efSearch = 64
        self.index.add(normalize_rows(vectors))

    def ranked(self, vector: np.ndarray, k: int) -> list[tuple[DocumentChunk, float]]:
        if k < 1:
            return []
        scores, indices = self.index.search(normalize_rows(vector.reshape(1, -1)), min(k, len(self.chunks)))
        matches = [(self.chunks[i], float(np.clip(score, -1, 1)))
                   for i, score in zip(indices[0], scores[0], strict=True) if i >= 0]
        return sorted(matches, key=lambda item: (-item[1], item[0].chunk_id))


if __name__ == "__main__":
    ensure_assets(asset_dir())
    print(f"Downloaded and verified {MODEL} in {asset_dir()}")
