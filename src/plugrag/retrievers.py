"""Retrievers (book ch. 1 and 12)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Protocol

import numpy as np

from .core import Chunk, Embedder, Hit, Retriever
from .models import tokenize
from .registry import register


def _merge_best(per_query: list[list[Hit]], k: int) -> list[Hit]:
    """Several query texts (e.g. from a query transform): keep each chunk's best score."""
    best: dict[str, Hit] = {}
    for hits in per_query:
        for h in hits:
            if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                best[h.chunk.id] = h
    return sorted(best.values(), key=lambda h: -h.score)[:k]


MERGES = ("max", "rrf", "interleave")


def search_merged(retriever: Retriever, queries: list[str], k: int, merge: str = "max", rrf_k: int = 60) -> list[Hit]:
    """Search with several query texts and combine the result lists.

    ``max``: each chunk keeps its best score. Simple, but scores from different
    queries are not always comparable, and one query can fill the whole result.
    ``rrf``: sum ``1 / (rrf_k + rank)``; favours chunks that many queries agree on.
    ``interleave``: every query's 1st hit, then every 2nd hit, and so on;
    no query can crowd out the others, however large its scores are.
    """
    if merge not in MERGES:
        raise ValueError(f"merge must be one of {MERGES}")
    if merge == "max" or len(queries) < 2:
        return retriever.search(queries, k)
    chunks: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    depth = max(k, rrf_k) if merge == "rrf" else k  # agreement can sit below the top k
    for q in queries:
        for rank, h in enumerate(retriever.search([q], depth), 1):
            cid = h.chunk.id
            chunks[cid] = h.chunk
            if merge == "rrf":
                scores[cid] = scores.get(cid, 0.0) + 1 / (rrf_k + rank)
            else:
                scores[cid] = max(scores.get(cid, 0.0), 1 / rank)
    # sorted() is stable: ties stay in query order
    return [Hit(chunks[c], s) for c, s in sorted(scores.items(), key=lambda p: -p[1])[:k]]


class ScoringRetriever(Protocol):
    """A retriever that can score every indexed chunk, which fusion needs."""

    def index(self, chunks: list[Chunk]) -> None: ...

    def scores(self, query: str) -> np.ndarray: ...


@register("retriever", "dense")
class DenseRetriever:
    """Ch. 1: cosine similarity over embeddings (brute force, in memory).

    Some models are trained with a marker in front of queries and/or passages
    (BGE: a query instruction; E5: ``"query: "`` and ``"passage: "``) and lose
    accuracy without it. Set ``query_prefix`` / ``doc_prefix`` for those.
    """

    def __init__(self, embedder: Embedder, query_prefix: str = "", doc_prefix: str = ""):
        self.embedder = embedder
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.matrix = self.embedder.embed([self.doc_prefix + c.text for c in chunks]) if chunks else np.zeros((0, 0))

    def scores(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0)
        return self.matrix @ self.embedder.embed([self.query_prefix + query])[0]

    def search(self, queries: list[str], k: int) -> list[Hit]:
        out = []
        for q in queries:
            s = self.scores(q)
            top = np.argsort(-s)[:k]
            out.append([Hit(self.chunks[i], float(s[i])) for i in top])
        return _merge_best(out, k)


@register("retriever", "bm25")
class BM25Retriever:
    """Keyword search with Okapi BM25. Finds exact terms (IDs, names, codes)
    that embeddings blur."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float64)
        self.avg = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.chunks))
        if not self.chunks:
            return s
        norm = self.k1 * (1 - self.b + self.b * self.lens / (self.avg or 1))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            tf = np.array([d[t] for d in self.tfs], dtype=np.float64)
            s += idf * tf * (self.k1 + 1) / (tf + norm)
        return s

    def search(self, queries: list[str], k: int) -> list[Hit]:
        out = []
        for q in queries:
            s = self.scores(q)
            top = [i for i in np.argsort(-s)[:k] if s[i] > 0]
            out.append([Hit(self.chunks[i], float(s[i])) for i in top])
        return _merge_best(out, k)


@register("retriever", "fusion")
class FusionRetriever:
    """Ch. 12: combine keyword and semantic search.

    ``method="weighted"`` (the book's version): min-max normalise both score
    lists over the whole corpus, then ``alpha * dense + (1 - alpha) * bm25``.
    ``method="rrf"``: reciprocal rank fusion, ``sum 1 / (60 + rank)``, which
    needs no score normalisation and is robust to outliers.
    """

    def __init__(self, embedder: Embedder, alpha: float = 0.5, method: str = "weighted",
                 rrf_k: int = 60, dense: ScoringRetriever | None = None, sparse: ScoringRetriever | None = None):
        if method not in ("weighted", "rrf"):
            raise ValueError("method must be 'weighted' or 'rrf'")
        self.dense: ScoringRetriever = dense or DenseRetriever(embedder)
        self.sparse: ScoringRetriever = sparse or BM25Retriever()
        self.alpha = alpha
        self.method = method
        self.rrf_k = rrf_k

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.dense.index(chunks)
        self.sparse.index(chunks)

    @staticmethod
    def _minmax(s: np.ndarray) -> np.ndarray:
        span = s.max() - s.min() if len(s) else 0
        return (s - s.min()) / span if span > 0 else np.zeros_like(s)

    def _fused(self, query: str) -> np.ndarray:
        d, b = self.dense.scores(query), self.sparse.scores(query)
        if self.method == "weighted":
            return self.alpha * self._minmax(d) + (1 - self.alpha) * self._minmax(b)
        fused = np.zeros(len(d))
        # A BM25 score of 0 is "no match", not a low rank: such chunks get nothing from BM25.
        for s, w, ranked in ((d, self.alpha, np.ones(len(d), dtype=bool)), (b, 1 - self.alpha, b > 0)):
            ranks = np.empty(len(s), dtype=np.int64)
            ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
            fused += ranked * w * 2 / (self.rrf_k + ranks)  # *2 keeps alpha=0.5 equal to plain RRF
        return fused

    def search(self, queries: list[str], k: int) -> list[Hit]:
        out = []
        for q in queries:
            if not self.chunks:
                continue
            s = self._fused(q)
            out.append([Hit(self.chunks[i], float(s[i])) for i in np.argsort(-s)[:k]])
        return _merge_best(out, k)
