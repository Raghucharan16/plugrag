import random

import pytest

from plugrag import Case, Document, HashingEmbedder, Pipeline, evaluate
from plugrag.chunkers import ContextualHeaders, FixedChunker, SemanticChunker
from plugrag.context import ContextWindow
from plugrag.core import Chunk, Hit


def random_text(seed):
    r = random.Random(seed)
    word = ["bus", "is", "a", "charging", "depot.", "Fare", "the the", "350", "km.", "x" * 60]
    return "".join(r.choice(word) + r.choice([" ", " ", " ", "  ", "\n", "\n\n"]) for _ in range(r.randint(1, 150)))


def squash(text):
    return " ".join(text.split())


CHUNKERS = [FixedChunker(80, 0), FixedChunker(80, 30), FixedChunker(50, 49), SemanticChunker(HashingEmbedder(64), 70)]


@pytest.mark.parametrize("chunker", CHUNKERS)
def test_spans_are_exact_and_full_window_rebuilds_the_document(chunker):
    for seed in range(60):
        doc = Document(random_text(seed), "d")
        chunks = chunker.split([doc])
        for c in chunks:
            assert c.text == doc.text[c.metadata["start"]:c.metadata["end"]]
            assert c.text == c.text.strip() != ""
        w = ContextWindow(size=len(chunks))
        w.index(chunks)
        hits = w.apply("q", [Hit(chunks[len(chunks) // 2], 1.0)])
        assert squash(hits[0].chunk.text) == squash(doc.text)


def hits_for(chunks, positions):
    return [Hit(chunks[p], 1 - i / 10) for i, p in enumerate(positions)]


@pytest.fixture
def numbered():
    return FixedChunker(4, 0).split([Document(" ".join(f"w{i:02}" for i in range(12)), "d")])


@pytest.mark.parametrize("positions, expected", [
    ([5], ["w04 w05 w06"]),
    ([0], ["w00 w01"]),
    ([5, 6], ["w04 w05 w06 w07"]),
    ([2, 5], ["w01 w02 w03 w04 w05 w06"]),  # touching windows
    ([9, 2], ["w08 w09 w10", "w01 w02 w03"]),  # apart: order of rank is kept
    ([1, 8, 4], ["w00 w01 w02 w03 w04 w05", "w07 w08 w09"]),
    ([1, 7, 4], ["w00 w01 w02 w03 w04 w05 w06 w07 w08"]),  # the last one bridges the first two
])
def test_window_expands_and_merges(numbered, positions, expected):
    w = ContextWindow(1)
    w.index(numbered)
    out = w.apply("q", hits_for(numbered, positions))
    assert [h.chunk.text for h in out] == expected
    assert out[0].chunk.id == numbered[positions[0]].id and out[0].score == 1


def test_window_stays_inside_the_document_and_leaves_other_chunks_alone():
    docs = [Document("aaa bbb", "x"), Document("ccc ddd", "y")]
    chunks = FixedChunker(4, 0).split(docs)
    w = ContextWindow(3)
    w.index(chunks)
    sql = Chunk("42", "sql::1", "sql::1", {"pinned": True})
    out = w.apply("q", [Hit(sql, 1), Hit(chunks[2], 0.9), Hit(chunks[0], 0.8)])
    assert [h.chunk.text for h in out] == ["42", "ccc ddd", "aaa bbb"]


def test_header_appears_once():
    chunks = ContextualHeaders(FixedChunker(4, 0)).split([Document("aaa bbb ccc", "d", {"title": "T"})])
    w = ContextWindow(1)
    w.index(chunks)
    assert w.apply("q", [Hit(chunks[1], 1)])[0].chunk.text == "Document: T\n\naaa bbb ccc"


def test_pipeline_finds_the_answer_next_to_the_match():
    text = ("Night buses to Goa leave from gate four. They board twenty minutes early. "
            "Day buses to Pune leave from gate nine. They board five minutes early.")
    cases = [Case("Night buses to Goa boarding", relevant=["twenty minutes"])]
    base = {"chunker": {"name": "fixed", "size": 45, "overlap": 0}, "retriever": "bm25", "k": 1}
    recall = {}
    for name, context in {"off": [], "on": "window"}.items():
        p = Pipeline.from_config({**base, "context": context}).build([Document(text, "d")])
        recall[name] = evaluate(p, cases)["recall"]
        assert evaluate(p, [Case("Night buses to Goa", relevant=[p.chunks[1].id])])["recall"] == (name == "on")
    assert recall == {"off": 0.0, "on": 1.0}


def test_size_must_be_positive():
    with pytest.raises(ValueError):
        ContextWindow(0)
