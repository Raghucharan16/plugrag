"""Chunkers (book ch. 1, 7 and 9)."""

from __future__ import annotations

import re

import numpy as np

from .core import LLM, Chunk, Chunker, Document, Embedder
from .registry import register

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def _chunks_from_pieces(doc: Document, pieces: list[str]) -> list[Chunk]:
    return [Chunk(text=p, id=f"{doc.id}::{i}", doc_id=doc.id, metadata={**doc.metadata, "position": i})
            for i, p in enumerate(pieces)]


@register("chunker", "fixed")
class FixedChunker:
    """Ch. 1: fixed-size character windows with overlap, cut at whitespace."""

    def __init__(self, size: int = 800, overlap: int = 100):
        if not 0 <= overlap < size:
            raise ValueError("need 0 <= overlap < size")
        self.size = size
        self.overlap = overlap

    def _pieces(self, text: str) -> list[str]:
        text = text.strip()
        out, start = [], 0
        while start < len(text):
            end = min(start + self.size, len(text))
            if end < len(text):
                cut = text.rfind(" ", start + self.size // 2, end)
                end = cut if cut > start else end
            out.append(text[start:end].strip())
            if end >= len(text):
                break
            nxt = max(end - self.overlap, start + 1)
            while 0 < nxt < len(text) and not text[nxt - 1].isspace():  # don't start mid-word
                nxt += 1
            start = nxt
        return [p for p in out if p]

    def split(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in _chunks_from_pieces(d, self._pieces(d.text))]


@register("chunker", "record")
class RecordChunker:
    """One chunk per document, unchanged. Right for CSV rows and schema docs,
    which are already small, self-contained units."""

    def split(self, docs: list[Document]) -> list[Chunk]:
        return [Chunk(text=d.text, id=f"{d.id}::0", doc_id=d.id, metadata=dict(d.metadata)) for d in docs]


@register("chunker", "semantic")
class SemanticChunker:
    """Ch. 9: split where the meaning shifts.

    Embed each sentence, measure the cosine distance between neighbours, and cut
    where the distance is in the top ``(100 - percentile)``% for that document.
    ``max_chars`` caps a chunk so a long uniform section still gets split.
    """

    def __init__(self, embedder: Embedder, percentile: float = 90, max_chars: int = 2000):
        self.embedder = embedder
        self.percentile = percentile
        self.max_chars = max_chars

    def _pieces(self, text: str) -> list[str]:
        sents = split_sentences(text)
        if len(sents) <= 2:
            return [" ".join(sents)] if sents else []
        vecs = self.embedder.embed(sents)
        dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
        threshold = np.percentile(dist, self.percentile)
        pieces, current = [], [sents[0]]
        for sent, d in zip(sents[1:], dist, strict=True):
            if d > threshold or sum(map(len, current)) + len(sent) > self.max_chars:
                pieces.append(" ".join(current))
                current = []
            current.append(sent)
        pieces.append(" ".join(current))
        return pieces

    def split(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in _chunks_from_pieces(d, self._pieces(d.text))]


@register("chunker", "contextual_headers")
class ContextualHeaders:
    """Ch. 7: prefix every chunk with where it came from.

    A chunk like "Revenue grew 12%" is unfindable without knowing *whose*
    revenue. Wraps another chunker and prepends a header built from the
    document title (from metadata, or written by the LLM if ``llm`` is given
    and ``use_llm_title`` is set). The header is embedded with the chunk.
    """

    def __init__(self, inner: Chunker | None = None, llm: LLM | None = None, use_llm_title: bool = False):
        self.inner: Chunker = inner if inner is not None else FixedChunker()
        self.llm = llm
        self.use_llm_title = use_llm_title

    def _title(self, doc: Document) -> str:
        if self.use_llm_title and self.llm is not None:
            from . import prompts

            return self.llm.complete(prompts.document_title(doc.text)).strip().strip('"')
        return str(doc.metadata.get("title") or doc.id)

    def split(self, docs: list[Document]) -> list[Chunk]:
        titles = {d.id: self._title(d) for d in docs}
        chunks = self.inner.split(docs)
        for c in chunks:
            header = titles[c.doc_id]
            c.metadata["header"] = header
            c.metadata["body"] = c.text
            c.text = f"Document: {header}\n\n{c.text}"
        return chunks
