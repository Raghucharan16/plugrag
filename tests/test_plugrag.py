import csv
import sqlite3

import numpy as np
import pytest

from plugrag import Case, Document, HashingEmbedder, Pipeline, available, compare, evaluate, register
from plugrag.chunkers import ContextualHeaders, FixedChunker, SemanticChunker
from plugrag.core import Chunk, Hit
from plugrag.models import ExtractiveLLM
from plugrag.retrievers import BM25Retriever, DenseRetriever, FusionRetriever
from plugrag.sources import CSVSource, FileSource, SQLSource
from plugrag.stages import HyDE, LLMReranker, ReliableRAG

DOCS = [
    Document("The refund window is 30 days from delivery. Refunds go to the original payment method.",
             "policy", {"title": "Refund policy"}),
    Document("Buses depart from Hyderabad at 22:00 and arrive in Bangalore at 06:30.", "schedule",
             {"title": "Bus schedule"}),
    Document("Error code E1234 means the battery temperature sensor is disconnected.", "manual",
             {"title": "Service manual"}),
]


class ScriptedLLM:
    """Returns canned replies by substring match, records prompts."""

    def __init__(self, rules):
        self.rules = rules
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        for key, reply in self.rules:
            if key in prompt:
                return reply(prompt) if callable(reply) else reply
        return ""


def chunks(texts):
    return [Chunk(t, f"c{i}", f"d{i}") for i, t in enumerate(texts)]


# ---- models -------------------------------------------------------------------


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(64)
    a, b = e.embed(["hello world", "hello world"]), e.embed(["hello world"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1)
    assert np.allclose(a[0], b[0])
    assert np.allclose(e.embed([""])[0], 0)


def test_extractive_llm_answers_from_context():
    from plugrag import prompts

    llm = ExtractiveLLM()
    contexts = ["Unrelated text.", "Buses depart at 22:00 from Hyderabad."]
    p = prompts.answer("When do buses depart from Hyderabad?", contexts)
    assert "22:00" in llm.complete(p)
    assert llm.complete(prompts.answer("zebra?", ["Nothing here."])) == "I don't know."


# ---- sources --------------------------------------------------------------------


def test_file_source_reads_text_and_skips_unknown(tmp_path):
    (tmp_path / "a.md").write_text("# Title\nhello", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("world", encoding="utf-8")
    (tmp_path / "c.bin").write_bytes(b"\x00\x01")
    docs = FileSource(str(tmp_path)).load()
    assert sorted(d.metadata["title"] for d in docs) == ["a", "b"]


def test_csv_source_one_record_per_row(tmp_path):
    p = tmp_path / "routes.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows([["route_id", "from", "to", "fare"], ["R1", "Hyderabad", "Bangalore", "899"],
                     ["R2", "Chennai", "", "650"]])
    docs = CSVSource(str(p), id_column="route_id").load()
    assert [d.id for d in docs] == [f"{p}#R1", f"{p}#R2"]
    assert docs[0].text == "routes record. route_id: R1; from: Hyderabad; to: Bangalore; fare: 899."
    assert "to:" not in docs[1].text  # empty values are dropped
    assert docs[0].metadata["row"]["fare"] == "899"


def test_sql_source_schema_rows_and_read_only(tmp_path):
    db = tmp_path / "fleet.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE depot (id INTEGER PRIMARY KEY, city TEXT);
        CREATE TABLE "bus fleet" (id INTEGER PRIMARY KEY, depot_id INTEGER REFERENCES depot(id), model TEXT);
        INSERT INTO depot VALUES (1, 'Hyderabad');
        INSERT INTO "bus fleet" VALUES (7, 1, 'EV-12');
    """)
    con.commit()
    con.close()
    docs = SQLSource(str(db), max_rows=5).load()
    schema = {d.metadata["table"]: d.text for d in docs if d.metadata["kind"] == "schema"}
    assert "Foreign keys: depot_id -> depot.id" in schema["bus fleet"]
    assert any(d.metadata["kind"] == "row" and "model: EV-12" in d.text for d in docs)
    only = SQLSource(f"sqlite:///{db}", tables=["depot"]).load()
    assert [d.metadata["table"] for d in only] == ["depot"]
    with pytest.raises(sqlite3.OperationalError):  # the source never opens for writing
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        c.execute("DELETE FROM depot")


# ---- chunkers ------------------------------------------------------------------


def test_fixed_chunker_covers_text_with_overlap_and_no_mid_word_starts():
    text = " ".join(f"word{i}" for i in range(400))
    pieces = [c.text for c in FixedChunker(size=200, overlap=50).split([Document(text, "d")])]
    assert all(len(p) <= 200 for p in pieces)
    assert set(" ".join(pieces).split()) == set(text.split())
    assert all(p.split()[0] in text.split() for p in pieces)
    with pytest.raises(ValueError):
        FixedChunker(size=10, overlap=10)


@pytest.mark.parametrize("overlap", [0, 100])
def test_fixed_chunker_keeps_text_without_spaces(overlap):
    text = "".join(chr(0x4E00 + i) for i in range(5000))  # e.g. Chinese, or a very long URL
    pieces = [c.text for c in FixedChunker(800, overlap).split([Document(text, "d")])]
    assert set("".join(pieces)) == set(text)
    assert all(len(p) <= 800 for p in pieces)


def test_semantic_chunker_splits_at_topic_change():
    text = ("Cats purr. Cats sleep a lot. Cats chase mice. Cats groom fur. "
            "Rockets burn fuel. Rockets reach orbit. Rockets carry satellites. Rockets launch fast.")
    pieces = [c.text for c in SemanticChunker(HashingEmbedder(), percentile=85).split([Document(text, "d")])]
    assert len(pieces) == 2
    assert pieces[0].startswith("Cats") and pieces[1].startswith("Rockets")


def test_contextual_headers_prefix_each_chunk():
    out = ContextualHeaders(FixedChunker(size=40, overlap=0)).split(DOCS[:1])
    assert len(out) > 1
    assert all(c.text.startswith("Document: Refund policy\n\n") for c in out)
    assert out[0].metadata["body"] in DOCS[0].text


# ---- retrievers ----------------------------------------------------------------


def test_bm25_finds_exact_codes_and_ignores_misses():
    r = BM25Retriever()
    r.index(chunks(["error E1234 battery sensor", "error E9999 door", "nothing"]))
    hits = r.search(["E1234"], 3)
    assert [h.chunk.id for h in hits] == ["c0"]


def test_fusion_combines_both_signals():
    cs = chunks(["battery temperature sensor fault", "code E1234", "unrelated text about weather"])
    f = FusionRetriever(HashingEmbedder(), alpha=0.5)
    f.index(cs)
    assert f.search(["E1234 battery temperature"], 3)[2].chunk.id == "c2"
    rrf = FusionRetriever(HashingEmbedder(), method="rrf")
    rrf.index(cs)
    assert rrf.search(["E1234"], 1)[0].chunk.id == "c1"
    with pytest.raises(ValueError):
        FusionRetriever(HashingEmbedder(), method="max")


def test_multiple_queries_keep_best_score_per_chunk():
    r = DenseRetriever(HashingEmbedder())
    r.index(chunks(["refund window", "bus schedule"]))
    hits = r.search(["refund", "refund window"], 5)
    assert len({h.chunk.id for h in hits}) == len(hits) == 2


def test_empty_index_returns_nothing():
    for r in (DenseRetriever(HashingEmbedder()), BM25Retriever(), FusionRetriever(HashingEmbedder())):
        r.index([])
        assert r.search(["anything"], 3) == []


# ---- query, rerank, verify -----------------------------------------------------


def test_hyde_searches_with_hypothetical_answer():
    llm = ScriptedLLM([("Write a passage", "Refunds are accepted within 30 days of delivery.")])
    assert HyDE(llm).transform("how long to return?") == [
        "how long to return?", "Refunds are accepted within 30 days of delivery."]
    assert HyDE(llm, keep_original=False).transform("q") == ["Refunds are accepted within 30 days of delivery."]


def test_llm_reranker_orders_by_score_and_is_stable():
    llm = ScriptedLLM([("about cats", "3"), ("about dogs", "Score: 9/10"), ("about fish", "no idea")])
    hits = [Hit(c, 1.0) for c in chunks(["about cats", "about dogs", "about fish"])]
    out = LLMReranker(llm).rerank("dogs?", hits, 2)
    assert [h.chunk.text for h in out] == ["about dogs", "about cats"]


def test_reliable_rag_filters_hits_and_checks_answer():
    llm = ScriptedLLM([("Answer to check", "No."), ("Context:\nrefund", "Yes"), ("Context:\nweather", "no")])
    hits = [Hit(c, 1.0) for c in chunks(["refund in 30 days", "weather is sunny"])]
    v = ReliableRAG(llm)
    kept = v.filter_hits("refund?", hits)
    assert [h.chunk.text for h in kept] == ["refund in 30 days"]
    assert v.check("refund?", "60 days", kept) is False
    assert v.check("refund?", "x", []) is False


# ---- pipeline, registry, evaluation ---------------------------------------------


def test_pipeline_end_to_end_offline():
    rag = Pipeline.from_config({"retriever": "fusion", "verifier": "reliable", "k": 2}).build(DOCS)
    ans = rag.ask("What does error code E1234 mean?")
    assert "battery temperature sensor" in ans.text
    assert ans.supported is True
    assert ans.trace["retrieved"][0].startswith("manual")


def test_pipeline_mixes_sources_with_their_own_chunkers(tmp_path):
    p = tmp_path / "fares.csv"
    p.write_text("route,fare\nHyderabad-Bangalore,899\nHyderabad-Chennai,750\n", encoding="utf-8")
    rag = Pipeline.from_config({"retriever": "bm25"})
    rag.add({"name": "csv", "path": str(p), "chunker": "record"}).build(DOCS)
    assert len(rag.chunks) == 2 + len(rag.stages["chunker"].split(DOCS))
    assert "750" in rag.ask("fare Hyderabad-Chennai").text


def test_nested_specs_and_unknown_plugins():
    rag = Pipeline.from_config({"chunker": {"name": "contextual_headers",
                                            "inner": {"stage": "chunker", "name": "semantic"}}})
    assert isinstance(rag.stages["chunker"].inner, SemanticChunker)
    with pytest.raises(ValueError, match="available"):
        Pipeline.from_config({"retriever": "nope"})


def test_custom_plugin_registration():
    @register("reranker", "reverse_test")
    class Reverse:
        def rerank(self, query, hits, k):
            return hits[::-1][:k]

    assert "reverse_test" in available("reranker")["reranker"]
    with pytest.raises(ValueError, match="already"):
        register("reranker", "reverse_test")(Reverse)


def test_evaluate_and_compare():
    cases = [Case("E1234 meaning", relevant=["battery temperature"], answer=["sensor"]),
             Case("Hyderabad bus departure time", relevant=["schedule"])]
    rag = Pipeline.from_config({"retriever": "bm25", "k": 2}).build(DOCS)
    m = evaluate(rag, cases)
    assert m["hit_rate"] == 1.0 and m["mrr"] == 1.0
    g = evaluate(rag, cases, generate=True)
    assert g["answer_match"] == 0.5  # only the first case has an expected answer
    res = compare({"dense": {"retriever": "dense"}, "fusion": {"retriever": "fusion"}}, cases,
                  setup=lambda p: p.build(DOCS))
    assert set(res) == {"dense", "fusion"} and all("mrr" in r for r in res.values())
