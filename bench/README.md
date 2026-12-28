# Benchmark

[BEIR](https://github.com/beir-cellar/beir) datasets have thousands of real passages and human relevance labels, so they can separate techniques that a toy corpus scores as equal.

```bash
pip install -e ".[st,bench]"
python bench/beir.py scifact
```

- **nDCG@10**: are the relevant passages at the top?
- **Recall@100**: are they found at all? This is the ceiling for a reranker.

## SciFact (5,183 abstracts, 300 test queries)

Embeddings: BAAI/bge-small-en-v1.5 with its query prefix.

| config | nDCG@10 | Recall@100 |
|---|---|---|
| bm25 | 0.6645 | 0.8892 |
| dense | 0.7127 | 0.9417 |
| fusion-weighted | **0.7171** | 0.9483 |
| fusion-rrf | 0.7157 | **0.9650** |

- Dense search clearly beats keyword search here.
- Fusion mainly finds *more* relevant passages. Its nDCG gain over dense is only 0.003 to 0.004, too small to call a win from 300 queries.
- `dense+rerank` has not been run with this script yet. An earlier prototype using the same two models scored 0.696 on SciFact, below dense alone: `ms-marco-MiniLM-L-6-v2` was trained on web searches, not scientific claims.

Speed is printed but not listed, because these runs shared the CPU with other work.
