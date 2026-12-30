"""Assemble stages into a pipeline from a plain config dict."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from .core import LLM, Answer, Chunk, Document, Embedder, Hit
from .models import ExtractiveLLM, HashingEmbedder
from .registry import build
from .retrievers import MERGES, search_merged

DEFAULT_CONFIG: dict[str, Any] = {
    "chunker": "fixed",
    "query": ["identity"],
    "merge": "max",  # how to combine results when there are several queries: max, rrf, interleave
    "retriever": "dense",
    "reranker": "none",
    "context": [],  # what the generator reads around the final hits, e.g. ["window"]
    "generator": "llm",
    "verifier": "none",
    "candidates": 20,  # first-stage hits handed to the reranker
    "k": 4,            # hits handed to the generator
}


@dataclass
class Pipeline:
    """A configured RAG pipeline.

    >>> rag = Pipeline.from_config({"retriever": "fusion", "reranker": "llm"})
    >>> rag.add({"name": "files", "path": "docs/"}).build()
    >>> rag.ask("What is the refund window?").text
    """

    config: dict[str, Any]
    embedder: Embedder
    llm: LLM
    stages: dict[str, Any] = field(default_factory=dict)
    sources: list[Any] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None, *, embedder: Embedder | None = None,
                    llm: LLM | None = None) -> Pipeline:
        cfg = {**DEFAULT_CONFIG, **copy.deepcopy(config or {})}
        for stage in ("query", "context"):  # stages that accept one plugin or a list
            if isinstance(cfg[stage], (str, dict)):
                cfg[stage] = [cfg[stage]]
        if cfg["merge"] not in MERGES:
            raise ValueError(f"merge must be one of {MERGES}, got {cfg['merge']!r}")
        p = cls(config=cfg, embedder=embedder or HashingEmbedder(), llm=llm or ExtractiveLLM())
        deps = {"embedder": p.embedder, "llm": p.llm}
        for stage in ("chunker", "retriever", "reranker", "generator", "verifier"):
            p.stages[stage] = build(stage, cfg[stage], deps)
        for stage in ("query", "context"):
            p.stages[stage] = [build(stage, spec, deps) for spec in cfg[stage]]
        return p

    def add(self, source: Any) -> Pipeline:
        """Add a source: a plugin instance or a spec like ``{"name": "csv", "path": ...}``.
        A source spec may carry its own ``chunker`` (e.g. ``"record"`` for CSV rows)."""
        if isinstance(source, (str, dict)):
            spec = {"name": source} if isinstance(source, str) else dict(source)
            chunker = spec.pop("chunker", None)
            obj = build("source", spec, {})
            self.sources.append((obj, build("chunker", chunker, self._deps()) if chunker else None))
        else:
            self.sources.append((source, None))
        return self

    def _deps(self) -> dict[str, Any]:
        return {"embedder": self.embedder, "llm": self.llm}

    def build(self, docs: list[Document] | None = None) -> Pipeline:
        """Load every source, chunk, and index. ``docs`` adds documents directly."""
        chunks: list[Chunk] = []
        if docs:
            chunks += self.stages["chunker"].split(docs)
        for src, chunker in self.sources:
            chunks += (chunker or self.stages["chunker"]).split(src.load())
        self.chunks = chunks
        self.stages["retriever"].index(chunks)
        for c in self.stages["context"]:
            c.index(chunks)
        return self

    def retrieve(self, question: str, trace: dict[str, Any] | None = None) -> list[Hit]:
        trace = trace if trace is not None else {}
        queries: list[str] = []
        for t in self.stages["query"]:
            for q in t.transform(question):
                if q not in queries:
                    queries.append(q)
        trace["queries"] = queries
        hits = search_merged(self.stages["retriever"], queries, self.config["candidates"], self.config["merge"])
        trace["retrieved"] = [h.chunk.id for h in hits]
        # Pinned hits (computed results, not passages) are not for a passage reranker to judge.
        k = self.config["k"]
        pinned = [h for h in hits if h.chunk.metadata.get("pinned")][:k]
        rest = [h for h in hits if not h.chunk.metadata.get("pinned")]
        hits = pinned + (self.stages["reranker"].rerank(question, rest, k - len(pinned)) if k > len(pinned) else [])
        trace["reranked"] = [h.chunk.id for h in hits]
        for c in self.stages["context"]:
            hits = c.apply(question, hits)
        return hits

    def ask(self, question: str) -> Answer:
        trace: dict[str, Any] = {}
        t0 = time.perf_counter()
        hits = self.retrieve(question, trace)
        verifier = self.stages["verifier"]
        hits = verifier.filter_hits(question, hits)
        trace["kept"] = [h.chunk.id for h in hits]
        text = self.stages["generator"].generate(question, hits)
        supported = verifier.check(question, text, hits)
        trace["seconds"] = round(time.perf_counter() - t0, 4)
        return Answer(text=text, hits=hits, supported=supported, trace=trace)
