import sqlite3
import time

import pytest

from plugrag import Document, ExtractiveLLM, Pipeline
from plugrag.retrievers import BM25Retriever
from plugrag.text2sql import ReadOnlySQLite, TextToSQLRetriever, extract_sql


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "fleet #1.db"  # '#' would cut a hand-built URI short
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE depot (id INTEGER PRIMARY KEY, city TEXT);
        CREATE TABLE bus (id INTEGER PRIMARY KEY, depot_id INTEGER REFERENCES depot(id), km REAL);
        CREATE TABLE salary (name TEXT, amount INTEGER);
        CREATE VIEW busy AS SELECT * FROM bus WHERE km > 150;
        CREATE VIEW payroll AS SELECT * FROM salary;
        INSERT INTO depot VALUES (1, 'Hyderabad'), (2, 'Chennai');
        INSERT INTO bus VALUES (1, 1, 100), (2, 1, 200), (3, 2, 300);
        INSERT INTO salary VALUES ('secret', 999);
    """)
    con.close()
    return str(path)


@pytest.fixture
def routes(tmp_path):
    path = tmp_path / "routes.csv"
    path.write_text("code,city,fare,rating\n007,Pune,900,4.5\n008,Goa,1100,\n009,Goa,1000,4\n", encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("reply, sql", [
    ("SELECT 1;", "SELECT 1"),
    ("Here you go:\n```sql\nSELECT a\nFROM t;\n```\nThis selects a.", "SELECT a\nFROM t"),
    ("with x as (select 1) select * from x", "with x as (select 1) select * from x"),
    ("NONE", None),
    ("DROP TABLE bus", None),
    ("", None),
])
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql


def test_aggregate_over_csv_with_inferred_types(routes):
    con = ReadOnlySQLite(csv_paths=[routes])
    columns, rows, more = con.run("SELECT avg(fare), max(rating) FROM routes")
    assert columns == ["avg(fare)", "max(rating)"] and rows == [(1000.0, 4.5)] and not more
    assert con.run("SELECT code FROM routes LIMIT 1")[1] == [("007",)]  # codes keep leading zeros
    assert con.run("SELECT count(*) FROM routes WHERE rating IS NULL")[1] == [(1,)]


def test_schema_describes_only_allowed_tables(db):
    con = ReadOnlySQLite(db, tables=["bus", "depot"])
    assert '"depot_id" references "depot" ("id")' in con.schema and "Hyderabad" in con.schema
    assert "salary" not in con.schema and "secret" not in con.schema
    with pytest.raises(ValueError, match="no such tables"):
        ReadOnlySQLite(db, tables=["buss"])


@pytest.mark.parametrize("sql", [
    "DELETE FROM bus",
    "INSERT INTO bus VALUES (9, 1, 1)",
    "WITH x AS (SELECT 1) DELETE FROM bus",
    "SELECT 1; DROP TABLE bus",
    "CREATE TEMP TABLE t AS SELECT 1",
    "ATTACH DATABASE 'evil.db' AS e",
    "VACUUM INTO 'copy.db'",
    "PRAGMA writable_schema = 1",
    "SELECT * FROM pragma_table_info('salary')",
    "SELECT load_extension('evil')",
    "SELECT * FROM salary",
    "SELECT (SELECT amount FROM salary) FROM bus",
    "SELECT count(*) FROM salary",
    "SELECT * FROM payroll",
    "SELECT sql FROM sqlite_master",
    "WITH bus AS (SELECT * FROM salary) SELECT * FROM bus",  # hides behind an allowed name
    "WITH busy AS (SELECT * FROM salary) SELECT * FROM busy",
    "SELECT count(*) FROM SALARY",
    "SELECT count(*) FROM main.salary",
    "SELECT count(*) FROM pragma_database_list",
    "SELECT EXISTS (SELECT 1 FROM salary)",
    "SELECT bus.id FROM bus JOIN salary ON salary.amount = bus.id",
    "SELECT rowid FROM salary",
    "SELECT 1 FROM bus UNION SELECT amount FROM salary",
])
@pytest.mark.parametrize("kind", ["file", "memory"])
def test_untrusted_sql_is_refused(db, routes, kind, sql):
    if kind == "file":
        con, check = ReadOnlySQLite(db, tables=["bus", "depot", "busy"]), "SELECT count(*) FROM bus"
    else:
        con, check = ReadOnlySQLite(csv_paths=[routes]), "SELECT count(*) FROM routes"
    with pytest.raises((sqlite3.Error, sqlite3.Warning)):
        con.run(sql)
    assert con.run(check)[1] == [(3,)]  # nothing changed, still usable


def test_allowed_view_and_cte_still_work(db):
    con = ReadOnlySQLite(db, tables=["busy", "bus"])
    assert con.run("WITH b AS (SELECT * FROM busy) SELECT count(*) FROM b")[1] == [(2,)]
    assert con.run("SELECT COUNT(*) FROM BUS")[1] == [(3,)]
    assert ReadOnlySQLite(db).run("SELECT amount FROM payroll")[1] == [(999,)]  # no `tables`: all readable
    with pytest.raises(ValueError, match="underlying tables"):
        ReadOnlySQLite(db, tables=["payroll"])


def test_runaway_query_and_huge_result_are_cut_off(db):
    con = ReadOnlySQLite(db, timeout=0.2, max_rows=2)
    start = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="interrupt"):
        con.run("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n")
    assert time.monotonic() - start < 3
    assert con.run("SELECT id FROM bus ORDER BY id") == (["id"], [(1,), (2,)], True)


def test_failed_query_is_retried_with_the_error(db):
    llm = ScriptedLLM("SELECT avg(kms) FROM bus", "SELECT avg(km) FROM bus")
    hit = TextToSQLRetriever(llm, url=db).query("average km?")
    assert "200.0" in hit.chunk.text and hit.chunk.metadata["sql"] == "SELECT avg(km) FROM bus"
    assert "no such column: kms" in llm.prompts[1]


def test_falls_back_to_inner_retriever(db):
    docs = [Document("Pets are not allowed on board.", "pets")]
    for llm in (ScriptedLLM("NONE"), ScriptedLLM("SELECT x FROM y", "SELECT x FROM y"), ExtractiveLLM()):
        cfg = {"name": "text_to_sql", "url": db, "inner": {"stage": "retriever", "name": "bm25"}}
        rag = Pipeline.from_config({"retriever": cfg}, llm=llm).build(docs)
        assert [h.chunk.doc_id for h in rag.retrieve("Are pets allowed?")] == ["pets"]


def test_sql_result_survives_reranking_and_k_is_respected(routes):
    docs = [Document(f"fare note {i}", f"n{i}") for i in range(5)]
    cfg = {"retriever": {"name": "text_to_sql", "csv": [routes], "inner": BM25Retriever()},
           "reranker": "llm", "k": 2}
    llm = ScriptedLLM("SELECT avg(fare) AS average FROM routes", *["9"] * 5)
    hits = Pipeline.from_config(cfg, llm=llm).build(docs).retrieve("fare average?")
    assert hits[0].chunk.metadata["kind"] == "sql_result" and "1000.0" in hits[0].chunk.text
    assert len(hits) == 2


def test_source_must_be_sqlite_or_csv(db, routes):
    for kwargs in ({}, {"url": db, "csv_paths": [routes]}, {"url": "postgresql://host/db"}):
        with pytest.raises(ValueError):
            ReadOnlySQLite(**kwargs)
