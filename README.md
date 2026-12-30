# plugrag

**Plug-and-play RAG where every technique is a swappable plugin, with built-in evaluation that tells you which techniques actually help on *your* data.**

Most RAG tools give you one fixed pipeline. Papers and tutorials give you dozens of techniques (semantic chunking, HyDE, hybrid search, reranking, self-verification, ...) but no easy way to combine them or to see whether they help. plugrag treats each technique as one implementation of one pipeline stage, so you can:

1. Connect your data: documents, CSV files and SQL databases.
2. Describe a pipeline as a small config dict.
3. Run the same questions through several configs and compare the metrics.

```
sources ─► chunker ─► index
question ─► query transforms ─► retriever ─► reranker ─► context ─► verifier (filter) ─► generator ─► verifier (check)
```

It runs fully offline out of the box (a hashing embedder plus an extractive stand-in "LLM", no keys, no downloads), so everything is testable. Swap in real models for real quality.

## Quick start

```bash
pip install -e ".[dev]"          # core needs only numpy
pip install -e ".[pdf,st,sql]"   # PDFs, sentence-transformers, non-SQLite databases
```

```python
from plugrag import Pipeline, OpenAICompatibleLLM, SentenceTransformerEmbedder

rag = Pipeline.from_config(
    {
        "chunker": {"name": "contextual_headers", "inner": {"stage": "chunker", "name": "semantic"}},
        "query": ["identity", "hyde"],
        "retriever": {"name": "fusion", "alpha": 0.5},
        "reranker": "llm",
        "verifier": "reliable",
        "candidates": 20,
        "k": 4,
    },
    embedder=SentenceTransformerEmbedder(),
    llm=OpenAICompatibleLLM("llama3.1", base_url="http://localhost:11434/v1"),  # Ollama, OpenAI, vLLM, ...
)
rag.add({"name": "files", "path": "docs/"})
rag.add({"name": "csv", "path": "routes.csv", "chunker": "record"})   # one chunk per row
rag.add({"name": "sql", "url": "fleet.db", "max_rows": 50, "chunker": "record"})
rag.build()

answer = rag.ask("What is the refund window for cancelled trips?")
print(answer.text, answer.supported)   # supported: did the verifier find it grounded?
print(answer.trace)                    # queries used, ids retrieved / reranked / kept, timing
```

## Compare techniques on your data

```python
from plugrag import compare, format_table, load_cases

cases = load_cases("eval.jsonl")   # {"question": ..., "relevant": ["text a relevant chunk contains"], "answer": [...]}
results = compare(
    {
        "baseline": {},
        "hybrid": {"retriever": "fusion"},
        "hybrid+rerank": {"retriever": "fusion", "reranker": "llm"},
        "semantic+hybrid": {"chunker": "semantic", "retriever": "fusion"},
    },
    cases,
    setup=lambda p: p.add({"name": "files", "path": "docs/"}).build(),
)
print(format_table(results))   # hit_rate, recall, mrr, precision (+ answer_match, supported with generate=True)
```

Retrieval metrics need no LLM, so comparing chunkers, retrievers and rerankers is cheap and deterministic.

To score a technique on a standard public benchmark instead, see [bench/](bench/README.md): on SciFact, BM25 gets 0.665 nDCG@10, dense 0.713 and weighted fusion 0.717.

Some embedding models expect a prefix on queries or passages: `{"name": "dense", "query_prefix": "query: ", "doc_prefix": "passage: "}` (E5 style).

## Questions that need the whole table

"What is the average fare?" cannot be answered from a few retrieved rows. `text_to_sql` has the LLM write a query, runs it, and adds the result to what the inner retriever finds:

```python
rag = Pipeline.from_config(
    {"retriever": {"name": "text_to_sql", "csv": ["routes.csv"], "inner": {"stage": "retriever", "name": "fusion"}}},
    llm=OpenAICompatibleLLM("llama3.1", base_url="http://localhost:11434/v1"),
)
```

Use `"url": "fleet.db"` for a SQLite database and `"tables": [...]` to limit what it may read. The generated SQL is treated as untrusted: SQLite itself refuses writes, `ATTACH`, `PRAGMA` and other tables, and results are capped in rows and time. The schema and two example rows per table are sent to the LLM.

## Search small, read wide

Small chunks match precisely but often cut a thought in half. `"context": "window"` (or `{"name": "window", "size": 2}`) searches with small chunks, then hands the LLM each hit together with its neighbours, merging windows that overlap.

[examples/context_window_demo.py](examples/context_window_demo.py), all-MiniLM-L6-v2, 12 questions:

| config | answers found | characters sent to the LLM |
|---|---|---|
| small chunks, k=2 | 9 of 12 | 233 |
| **small chunks + window, k=2** | **12 of 12** | **419** |
| small chunks, k=5 | 11 of 12 | 567 |
| large chunks, k=2 | 9 of 12 | 559 |
| small chunks + window, k=1 | 9 of 12 | 298 |
| small chunks, k=3 | 10 of 12 | 349 |

With k=1 the window has no edge over simply fetching more small chunks. The text was written for this demo, with answers placed near rather than in the matching sentence, so measure it on your own documents.

## Plugins

| Stage | Plugins | Technique |
|---|---|---|
| source | `files` (txt/md/pdf), `csv`, `sql` (SQLite or any SQLAlchemy URL; schema docs plus optional rows, read-only) | Structured data as records |
| chunker | `fixed`, `semantic`, `contextual_headers` (wraps another), `record` | Semantic chunking, contextual chunk headers |
| query | `identity`, `rewrite`, `step_back`, `decompose`, `hyde` | Query transformations, Hypothetical Document Embedding |
| retriever | `dense`, `bm25`, `fusion` (`weighted` or `rrf`), `text_to_sql` (wraps another) | Fusion retrieval, text-to-SQL |
| context | `window` | Context enrichment window |
| reranker | `none`, `llm`, `cross_encoder` | Reranking |
| generator | `llm` | Answer with citations |
| verifier | `none`, `reliable` | Reliable RAG: grade hits, check grounding |

When a query transform produces several queries, `"merge"` decides how their results combine: `max` (default, best score wins), `rrf` (rewards agreement between queries) or `interleave` (every query gets a share, for when one sub-query crowds out the rest).

Write your own in a few lines:

```python
from plugrag import register

@register("reranker", "newest_first")
class NewestFirst:
    def rerank(self, query, hits, k):
        return sorted(hits, key=lambda h: h.chunk.metadata.get("date", ""), reverse=True)[:k]
```

A constructor parameter named `embedder` or `llm` is filled in with the pipeline's shared models automatically.

## Roadmap

Following the technique catalogue in [RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) and Nir Diamant's book *RAG Made Simple*:

- [x] Query transformations: rewrite, step-back, sub-query decomposition
- [ ] Proposition chunking, document augmentation (questions per chunk)
- [x] Context enrichment window
- [ ] Relevant segment extraction, contextual compression
- [ ] Hierarchical indices, RAPTOR
- [x] Text-to-SQL for aggregate questions over SQLite and CSV
- [ ] Text-to-SQL for other databases
- [ ] Corrective RAG, Self-RAG, adaptive retrieval
- [ ] Graph RAG
- [ ] Persistent vector stores (Chroma, Qdrant, pgvector) behind the retriever interface
- [ ] CLI: `plugrag compare configs/*.toml --eval eval.jsonl`

## Credits

The technique catalogue and its explanations come from Nir Diamant's [RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) and his book *RAG Made Simple*. plugrag is an independent implementation written from the techniques' descriptions and original papers; it contains no code from that repository, which has its own non-commercial license.

## License

Apache-2.0
