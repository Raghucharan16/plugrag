import pytest

from plugrag import Case, Document, ExtractiveLLM, HashingEmbedder, Pipeline, evaluate
from plugrag.core import Chunk, Hit
from plugrag.evaluate import score_case
from plugrag.retrievers import search_merged
from plugrag.stages import Decompose, Rewrite, StepBack, parse_queries


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt):
        return self.reply


class FakeRetriever:
    """Returns a fixed ranking per query."""

    def __init__(self, rankings):
        self.rankings = rankings

    def index(self, chunks):
        pass

    def search(self, queries, k):
        hits = [Hit(Chunk(c, c, c), s) for q in queries for c, s in self.rankings[q]]
        return sorted(hits, key=lambda h: -h.score)[:k]


@pytest.mark.parametrize("reply, expected", [
    ("one?\ntwo?", ["one?", "two?"]),
    ("Here are the questions:\n\n1. one?\n2) two?\n- three?", ["one?", "two?", "three?"]),
    ("Sub-query 1: one?\n**Question 2:** two?", ["one?", "two?"]),
    ('"one?"\nONE?', ["one?"]),
    ('Search query: "one?"', ["one?"]),
    ("3.5 kWh per km?\n2024 revenue?", ["3.5 kWh per km?", "2024 revenue?"]),  # numbers are not list markers
    ("Query planning in databases", ["Query planning in databases"]),
    ("  \n", []),
])
def test_parse_queries(reply, expected):
    assert parse_queries(reply, 4) == expected


def test_rewrite_replaces_and_step_back_adds():
    assert Rewrite(FakeLLM("specific")).transform("vague") == ["specific"]
    assert Rewrite(FakeLLM("specific"), keep_original=True).transform("vague") == ["vague", "specific"]
    assert StepBack(FakeLLM("broad")).transform("narrow") == ["narrow", "broad"]


def test_decompose_caps_and_dedupes():
    assert Decompose(FakeLLM("a\nb\nc"), max_queries=2, keep_original=False).transform("q") == ["a", "b"]
    assert Decompose(FakeLLM("q")).transform("q") == ["q"]  # already simple
    with pytest.raises(ValueError):
        Decompose(FakeLLM(""), max_queries=1)


@pytest.mark.parametrize("cls", [Rewrite, StepBack, Decompose])
def test_empty_reply_and_offline_llm_fall_back_to_the_question(cls):
    assert cls(FakeLLM(""), keep_original=False).transform("q?") == ["q?"]
    assert cls(ExtractiveLLM()).transform("fares and\nrefunds?")[0].split() == ["fares", "and", "refunds?"]


def test_merge_strategies():
    r = FakeRetriever({"q1": [("a", 9.0), ("b", 8.0), ("s", 7.0)], "q2": [("c", 0.3), ("s", 0.2)]})

    def ids(merge, k):
        return [h.chunk.id for h in search_merged(r, ["q1", "q2"], k, merge)]

    assert ids("max", 2) == ["a", "b"]  # q1's larger scores crowd q2 out
    assert ids("interleave", 2) == ["a", "c"]  # one each
    assert ids("rrf", 1) == ["s"]  # both queries found it
    assert len(ids("interleave", 10)) == len(set(ids("interleave", 10))) == 4
    with pytest.raises(ValueError):
        search_merged(r, ["q1"], 2, "nope")


def test_recall_counts_every_needed_piece():
    hits = [Hit(Chunk("refund in 7 days", "c1", "refunds"), 1.0)]
    m = score_case(hits, Case("q", relevant=["refunds", "luggage"]))
    assert m["hit_rate"] == 1.0 and m["recall"] == 0.5
    assert "recall" not in score_case(hits, Case("q"))


def test_decompose_with_interleave_covers_both_parts():
    docs = [Document(f"battery voltage temperature range note {i}", f"battery{i}") for i in range(4)]
    docs += [Document(f"unrelated filler text {i}", f"filler{i}") for i in range(10)]
    docs.append(Document("Pets stay home.", "pets"))
    llm = FakeLLM("battery voltage temperature range?\npets?")
    case = [Case("Battery limits, and also pets?", relevant=["battery", "pets"])]
    base = {"retriever": "bm25", "k": 2, "query": {"name": "decompose", "keep_original": False}}

    def recall(merge):
        p = Pipeline.from_config({**base, "merge": merge}, llm=llm, embedder=HashingEmbedder()).build(docs)
        return evaluate(p, case)["recall"]

    assert recall("max") == 0.5  # both slots go to the battery sub-query
    assert recall("interleave") == 1.0


def test_bad_merge_is_rejected_when_configuring():
    with pytest.raises(ValueError, match="merge"):
        Pipeline.from_config({"merge": "nope"})
