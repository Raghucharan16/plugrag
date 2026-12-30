"""Data types and the stage interfaces every plugin implements.

A RAG pipeline is a fixed sequence of stages. Each stage is an interface, and
each technique (semantic chunking, HyDE, fusion retrieval, ...) is one
implementation of one stage. Swapping a technique means swapping one plugin.

    sources -> chunker -> index
    question -> query transforms -> retriever -> reranker -> context -> generator -> verifier
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class Document:
    """One unit loaded from a source: a file, a CSV row, a table's schema."""

    text: str
    id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A searchable piece of a document."""

    text: str
    id: str
    doc_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    """A chunk returned for a query, with the score of the stage that produced it."""

    chunk: Chunk
    score: float


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    supported: bool | None = None  # set by a verifier, None if none ran
    trace: dict[str, Any] = field(default_factory=dict)  # what every stage did


# ---- model interfaces -------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row per text."""


@runtime_checkable
class LLM(Protocol):
    def complete(self, prompt: str) -> str: ...


# ---- stage interfaces -------------------------------------------------------


@runtime_checkable
class Source(Protocol):
    def load(self) -> list[Document]: ...


@runtime_checkable
class Chunker(Protocol):
    def split(self, docs: list[Document]) -> list[Chunk]: ...


@runtime_checkable
class QueryTransform(Protocol):
    def transform(self, query: str) -> list[str]:
        """Return the texts to search with (one or more)."""


@runtime_checkable
class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, queries: list[str], k: int) -> list[Hit]: ...


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...


@runtime_checkable
class ContextTransform(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def apply(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Change what the generator reads, after ranking is final."""


@runtime_checkable
class Generator(Protocol):
    def generate(self, query: str, hits: list[Hit]) -> str: ...


@runtime_checkable
class Verifier(Protocol):
    def filter_hits(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Drop hits that are not relevant before generation."""

    def check(self, query: str, answer: str, hits: list[Hit]) -> bool:
        """Is the answer supported by the hits?"""
