"""Score plugrag configs on BEIR, the standard zero-shot retrieval benchmark.

    pip install -e ".[st,bench]"
    python bench/beir.py scifact
    python bench/beir.py scifact --only bm25 dense --max-queries 50

Each config is an ordinary pipeline config, so a new technique is benchmarked by
adding a line to ``CONFIGS``. BEIR documents are already passages, so each is
indexed whole (title + text). Document embeddings are cached in ``bench/.cache``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from plugrag import Document, Pipeline, SentenceTransformerEmbedder
from plugrag.evaluate import ndcg_at_k, recall_at_k

CACHE = Path(__file__).parent / ".cache"
DENSE = {"name": "dense", "query_prefix": "Represent this sentence for searching relevant passages: "}
NESTED = {"stage": "retriever", **DENSE}

CONFIGS = {
    "bm25": {"retriever": "bm25"},
    "dense": {"retriever": DENSE},
    "fusion-weighted": {"retriever": {"name": "fusion", "dense": NESTED}},
    "fusion-rrf": {"retriever": {"name": "fusion", "method": "rrf", "dense": NESTED}},
    "dense+rerank": {"retriever": DENSE, "reranker": "cross_encoder", "candidates": 50},
}


class CachedEmbedder:
    """Every config embeds the same corpus, so keep large batches on disk."""

    def __init__(self, model: str):
        self.model = model
        self.inner = SentenceTransformerEmbedder(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        if len(texts) < 100:
            return self.inner.embed(texts)
        key = hashlib.sha256("\0".join([self.model, *texts]).encode()).hexdigest()[:24]
        path = CACHE / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.inner.embed(texts)
        CACHE.mkdir(exist_ok=True)
        np.save(path, vectors)
        return vectors


def load(name: str) -> tuple[list[Document], dict[str, str], dict[str, dict[str, int]]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def rows(part: str) -> list[dict]:
        path = f"{part}/{part}-00000-of-00001.parquet"
        return pq.read_table(hf_hub_download(f"BeIR/{name}", path, repo_type="dataset")).to_pylist()

    docs = [Document(f"{d.get('title') or ''}\n{d['text']}".strip(), str(d["_id"])) for d in rows("corpus")]
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(hf_hub_download(f"BeIR/{name}-qrels", "test.tsv", repo_type="dataset"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["score"]) > 0:
                qrels[r["query-id"]][r["corpus-id"]] = int(r["score"])
    queries = {str(q["_id"]): q["text"] for q in rows("queries") if str(q["_id"]) in qrels}
    return docs, queries, dict(qrels)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="e.g. scifact nfcorpus fiqa")
    ap.add_argument("--only", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()
    embedder = CachedEmbedder(args.model)
    for name in args.datasets:
        docs, queries, qrels = load(name)
        qids = sorted(queries)[: args.max_queries]
        print(f"\n{name}: {len(docs)} docs, {len(qids)} queries\n\n| config | nDCG@10 | Recall@100 | ms/query |")
        print("|---|---|---|---|", flush=True)
        for label in args.only:
            cfg = {"candidates": 100, **CONFIGS[label], "chunker": "record", "k": 100}
            rag = Pipeline.from_config(cfg, embedder=embedder).build(docs)
            t0 = time.perf_counter()
            runs = {q: [h.chunk.doc_id for h in rag.retrieve(queries[q])] for q in qids}
            ms = 1000 * (time.perf_counter() - t0) / len(qids)
            ndcg = np.mean([ndcg_at_k(runs[q], qrels[q], 10) for q in qids])
            recall = np.mean([recall_at_k(runs[q], qrels[q], 100) for q in qids])
            print(f"| {label} | {ndcg:.4f} | {recall:.4f} | {ms:.0f} |", flush=True)


if __name__ == "__main__":
    main()
