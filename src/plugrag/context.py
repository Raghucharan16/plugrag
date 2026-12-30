"""Context transforms: change what the generator reads after ranking is done
(book ch. 8). Search wants small, focused chunks; reading wants complete thoughts."""

from __future__ import annotations

from .core import Chunk, Hit
from .registry import register


@register("context", "window")
class ContextWindow:
    """Ch. 8: add the ``size`` chunks before and after each hit.

    Windows that overlap or touch are merged into one passage at the best rank,
    so the generator never reads the same text twice. Chunks are joined by their
    exact position in the source, so overlap between them is not repeated.
    Chunks without that position (CSV rows, SQL results, chunkers that do not
    set ``start``/``end``) are passed through unchanged.
    """

    def __init__(self, size: int = 1):
        if size < 1:
            raise ValueError("size must be at least 1")
        self.size = size
        self._chunks: dict[tuple[str, int], Chunk] = {}

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = {(c.doc_id, c.metadata["position"]): c for c in chunks
                        if {"position", "start", "end"} <= c.metadata.keys()}

    def apply(self, query: str, hits: list[Hit]) -> list[Hit]:
        groups: list[tuple[Hit, set[int]]] = []  # best-ranked hit of the group, positions it covers
        for h in hits:
            doc, pos = h.chunk.doc_id, h.chunk.metadata.get("position")
            if pos is None or (doc, pos) not in self._chunks:
                groups.append((h, set()))
                continue
            window = {p for p in range(pos - self.size, pos + self.size + 1) if (doc, p) in self._chunks}
            touching = [g for g in groups if g[1] and g[0].chunk.doc_id == doc
                        and min(g[1]) <= max(window) + 1 and min(window) <= max(g[1]) + 1]
            if not touching:
                groups.append((h, window))
                continue
            first, *others = touching  # one new window can bridge two earlier groups
            first[1].update(window, *(g[1] for g in others))
            groups = [g for g in groups if not any(g is o for o in others)]
        return [Hit(self._join(h.chunk, sorted(ps)), h.score) if len(ps) > 1 else h for h, ps in groups]

    def _join(self, best: Chunk, positions: list[int]) -> Chunk:
        parts = [self._chunks[best.doc_id, p] for p in positions]
        text, end = "", 0
        for c in parts:
            body = c.metadata.get("body", c.text)
            start = c.metadata["start"]
            if text and start > end:  # only whitespace lies between consecutive chunks
                text += "\n" if start - end > 1 else " "
            text += body[max(end - start, 0):] if text else body
            end = max(end, c.metadata["end"])
        header = best.metadata.get("header")
        meta = {**best.metadata, "body": text, "start": parts[0].metadata["start"], "end": end,
                "chunk_ids": [c.id for c in parts]}
        return Chunk(f"Document: {header}\n\n{text}" if header else text, best.id, best.doc_id, meta)
