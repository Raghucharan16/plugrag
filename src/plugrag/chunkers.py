"""Chunkers (book ch. 1, 7 and 9)."""

from __future__ import annotations

import re

import numpy as np

from .core import LLM, Chunk, Chunker, Document, Embedder
from .registry import register

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


Span = tuple[int, int]


def _trim(text: str, start: int, end: int) -> Span:
    """Shrink a span so it neither starts nor ends with whitespace."""
    piece = text[start:end]
    return start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())


def sentence_spans(text: str) -> list[Span]:
    cuts = [(0, 0), *(m.span() for m in _SENTENCE.finditer(text)), (len(text), len(text))]
    spans = [_trim(text, a[1], b[0]) for a, b in zip(cuts, cuts[1:], strict=False)]
    return [(s, e) for s, e in spans if s < e]


def _chunks_from_spans(doc: Document, spans: list[Span]) -> list[Chunk]:
    """``start``/``end`` locate the chunk in ``doc.text``: ``text == doc.text[start:end]``."""
    return [Chunk(text=doc.text[s:e], id=f"{doc.id}::{i}", doc_id=doc.id,
                  metadata={**doc.metadata, "position": i, "start": s, "end": e})
            for i, (s, e) in enumerate(spans)]


@register("chunker", "fixed")
class FixedChunker:
    """Ch. 1: fixed-size character windows with overlap, cut at whitespace."""

    def __init__(self, size: int = 800, overlap: int = 100):
        if not 0 <= overlap < size:
            raise ValueError("need 0 <= overlap < size")
        self.size = size
        self.overlap = overlap

    def _spans(self, text: str) -> list[Span]:
        out = []
        start, stop = _trim(text, 0, len(text))
        text = text[:stop]
        while start < len(text):
            end = min(start + self.size, len(text))
            if end < len(text):
                cut = max(text.rfind(ws, start + self.size // 2, end) for ws in " \n")
                end = cut if cut > start else end
            out.append(_trim(text, start, end))
            if end >= len(text):
                break
            nxt = max(end - self.overlap, start + 1)
            # Don't start mid-word, but never skip past `end`: that text is in no chunk yet.
            while nxt < end and not text[nxt - 1].isspace():
                nxt += 1
            start = nxt
        return [(s, e) for s, e in out if s < e]

    def split(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in _chunks_from_spans(d, self._spans(d.text))]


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

    def _spans(self, text: str) -> list[Span]:
        sents = sentence_spans(text)
        if len(sents) <= 2:
            return [(sents[0][0], sents[-1][1])] if sents else []
        vecs = self.embedder.embed([text[s:e] for s, e in sents])
        dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
        threshold = np.percentile(dist, self.percentile)
        out = [sents[0]]
        for (s, e), d in zip(sents[1:], dist, strict=True):
            if d > threshold or e - out[-1][0] > self.max_chars:
                out.append((s, e))
            else:
                out[-1] = (out[-1][0], e)
        return out

    def split(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in _chunks_from_spans(d, self._spans(d.text))]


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
