import math

import numpy as np
import pytest

from plugrag import HashingEmbedder, Pipeline
from plugrag.core import Chunk
from plugrag.evaluate import ndcg_at_k, recall_at_k
from plugrag.retrievers import DenseRetriever, FusionRetriever


def test_ndcg_uses_linear_gain_and_ideal_order():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], rel) == 1.0
    ideal = 2 + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a"], rel) == pytest.approx((1 + 2 / math.log2(3)) / ideal)
    assert ndcg_at_k(["x", "a"], rel, k=1) == 0.0
    assert ndcg_at_k(["a"], {}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 2, "c": 0}, k=2) == 0.5
    assert recall_at_k(["a"], {}) == 0.0


class RecordingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.seen = []

    def embed(self, texts):
        self.seen += texts
        return super().embed(texts)


def test_dense_prefixes_reach_the_embedder_through_nested_config():
    e = RecordingEmbedder()
    dense = {"stage": "retriever", "name": "dense", "query_prefix": "query: ", "doc_prefix": "passage: "}
    p = Pipeline.from_config({"retriever": {"name": "fusion", "dense": dense}}, embedder=e)
    assert isinstance(p.stages["retriever"].dense, DenseRetriever)
    p.stages["retriever"].index([Chunk("hello", "c", "d")])
    hits = p.retrieve("hi")
    assert e.seen == ["passage: hello", "query: hi"]
    assert hits[0].chunk.text == "hello"  # the prefix is not stored


class FixedScores:
    def __init__(self, scores):
        self.s = np.array(scores, dtype=float)

    def index(self, chunks):
        pass

    def scores(self, query):
        return self.s


def test_rrf_gives_no_credit_for_a_missing_keyword_match():
    """Chunks BM25 did not match at all must not be ranked by index position."""
    f = FusionRetriever(HashingEmbedder(), method="rrf", dense=FixedScores([0.1, 0.2, 0.3]),
                        sparse=FixedScores([0.0, 0.0, 0.0]))
    f.index([Chunk(t, t, t) for t in "abc"])
    hits = f.search(["q"], 3)
    assert [h.chunk.id for h in hits] == ["c", "b", "a"]
    assert hits[0].score == pytest.approx(1 / 61)
