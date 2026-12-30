"""Text-to-SQL: answer questions that need the whole table, not a few rows.

"What is the average fare?" cannot be answered by retrieving similar rows. This
retriever asks the LLM for a SQL query, runs it, and hands the result to the
generator as context.

The SQL is written by an LLM that may have been steered by whoever wrote the
question, so it is treated as untrusted. The limits are enforced by SQLite
itself, not by inspecting the query text.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from . import prompts
from .core import LLM, Chunk, Hit, Retriever
from .registry import register

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit"}
_INT = re.compile(r"-?(0|[1-9]\d{0,17})")  # "007" stays text: it is a code, not a number
_REAL = re.compile(r"-?(0|[1-9]\d*)\.\d+")


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _load_csv(con: sqlite3.Connection, path: Path, encoding: str = "utf-8-sig") -> None:
    with path.open(newline="", encoding=encoding) as f:
        reader = csv.reader(f)
        header = [h.strip() or f"column_{i + 1}" for i, h in enumerate(next(reader, []))]
        if not header:
            raise ValueError(f"{path} is empty")
        rows = [[v if v != "" else None for v in (r + [""] * len(header))[: len(header)]] for r in reader if r]
    types = []
    for i in range(len(header)):
        values = [r[i] for r in rows if r[i] is not None]
        if values and all(_INT.fullmatch(v or "") for v in values):
            types.append("INTEGER")
        elif values and all(_INT.fullmatch(v or "") or _REAL.fullmatch(v or "") for v in values):
            types.append("REAL")
        else:
            types.append("TEXT")
    table = _quote(path.stem)
    con.execute(f"CREATE TABLE {table} ({', '.join(f'{_quote(h)} {t}' for h, t in zip(header, types, strict=True))})")
    con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(header))})", rows)


class ReadOnlySQLite:
    """Runs one untrusted SELECT at a time: no writes, no ATTACH or PRAGMA, no
    tables outside ``tables``, and limits on time, rows and value size."""

    def __init__(self, url: str | None = None, csv_paths: list[str] | None = None, tables: list[str] | None = None,
                 max_rows: int = 50, timeout: float = 5.0):
        if (url is None) == (not csv_paths):
            raise ValueError("give either a SQLite database (url) or CSV files (csv)")
        if url is not None and "://" in url and not url.startswith("sqlite:///"):
            raise ValueError("text_to_sql supports SQLite and CSV only: other databases need a read-only account")
        self.max_rows = max_rows
        self.timeout = timeout
        if url is not None:
            path = Path(url.removeprefix("sqlite:///")).resolve()
            self.con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False)
        else:
            self.con = sqlite3.connect(":memory:", check_same_thread=False)
            for p in csv_paths or []:
                _load_csv(self.con, Path(p))
            self.con.commit()
        names = [r[0] for r in self.con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        if missing := set(tables or []) - set(names):
            raise ValueError(f"no such tables: {sorted(missing)}")
        self.tables = [n for n in names if not tables or n in tables]
        self._readable = {n.lower() for n in self.tables}
        self._hidden = {n.lower() for n in names} - self._readable
        self.schema = "\n".join(self._describe(t) for t in self.tables)
        if hasattr(self.con, "setlimit"):  # Python 3.11+
            self.con.setlimit(0, 1_000_000)  # SQLITE_LIMIT_LENGTH: longest string a query may build
        self.con.set_authorizer(self._authorize)
        for t in self.tables:
            try:
                self.con.execute(f"SELECT * FROM {_quote(t)} LIMIT 0")
            except sqlite3.DatabaseError as e:
                raise ValueError(f"cannot read {t!r}: a view needs its underlying tables in `tables` too ({e})") from e

    def _describe(self, table: str) -> str:
        t = _quote(table)
        cols = [f"{_quote(r[1])} {r[2] or 'ANY'}" for r in self.con.execute(f"PRAGMA table_info({t})")]
        lines = [f"Table {t} ({', '.join(cols)})"]
        for r in self.con.execute(f"PRAGMA foreign_key_list({t})").fetchall():
            if r[2] in self.tables:
                lines.append(f"  {_quote(r[3])} references {_quote(r[2])}" + (f" ({_quote(r[4])})" if r[4] else ""))
        for row in self.con.execute(f"SELECT * FROM {t} LIMIT 2"):
            lines.append("  example row: " + ", ".join(_cell(v) for v in row))
        return "\n".join(lines)

    def _authorize(self, action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
        if action not in _ALLOWED:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        # `trigger` names the enclosing view, but also any CTE, so a query can choose it: never trust it.
        if action == sqlite3.SQLITE_READ and not self._may_read((arg1 or "").lower(), arg2, db):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _may_read(self, table: str, column: str | None, db: str | None) -> bool:
        if table in self._readable:
            return True
        # Counting rows of a CTE or subquery reports its name with no column and no
        # database. That is fine unless the name is that of something real.
        return not column and db is None and table not in self._hidden and not table.startswith(("sqlite_", "pragma_"))

    def run(self, sql: str) -> tuple[list[str], list[tuple], bool]:
        """Return column names, up to ``max_rows`` rows, and whether more exist."""
        deadline = time.monotonic() + self.timeout
        self.con.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cur = self.con.cursor()
        try:
            cur.execute(sql)
            if cur.description is None:
                raise sqlite3.DatabaseError("not a query")
            rows = cur.fetchmany(self.max_rows + 1)
            return [d[0] for d in cur.description], rows[: self.max_rows], len(rows) > self.max_rows
        finally:
            cur.close()
            self.con.set_progress_handler(None, 0)


def _cell(value: Any) -> str:
    text = "NULL" if value is None else " ".join(str(value).split())
    return text if len(text) <= 200 else text[:197] + "..."


def extract_sql(reply: str) -> str | None:
    """The query in an LLM reply, or None if it declined or wrote no query."""
    m = re.search(r"```(?:\w*\n)?(.*?)```", reply, re.S)
    m = re.search(r"\b(?:select|with)\b.*", m.group(1) if m else reply, re.S | re.I)
    return m.group().strip().rstrip(";").strip() if m else None


@register("retriever", "text_to_sql")
class TextToSQLRetriever:
    """Put a SQL result in front of the hits of another retriever.

    ``url`` is a SQLite file, or ``csv`` a list of CSV files (one table each).
    If the LLM says the tables cannot answer, or its SQL keeps failing, only
    the ``inner`` retriever's hits are returned. A failing query is sent back
    with its error message up to ``attempts`` times in total.
    """

    def __init__(self, llm: LLM, url: str | None = None, csv: list[str] | None = None,
                 inner: Retriever | None = None, tables: list[str] | None = None, max_rows: int = 50,
                 timeout: float = 5.0, attempts: int = 2):
        self.llm = llm
        self.inner = inner
        self.attempts = attempts
        self.db = ReadOnlySQLite(url, csv, tables, max_rows, timeout)

    def index(self, chunks: list[Chunk]) -> None:
        if self.inner:
            self.inner.index(chunks)

    def query(self, question: str) -> Hit | None:
        error = None
        for _ in range(self.attempts):
            sql = extract_sql(self.llm.complete(prompts.text_to_sql(question, self.db.schema, error)))
            if sql is None:
                return None
            try:
                columns, rows, more = self.db.run(sql)
            except (sqlite3.Error, sqlite3.Warning, OverflowError) as e:
                error = (sql, str(e))
                continue
            lines = [" | ".join(columns), *(" | ".join(_cell(v) for v in r) for r in rows)]
            note = f"first {len(rows)} rows, more exist" if more else f"{len(rows)} rows"
            text = f"Database query: {sql}\nResult ({note}):\n" + "\n".join(lines)
            cid = "sql::" + hashlib.sha256(sql.encode()).hexdigest()[:12]
            return Hit(Chunk(text, cid, cid, {"kind": "sql_result", "sql": sql, "pinned": True}), 1.0)
        return None

    def search(self, queries: list[str], k: int) -> list[Hit]:
        hit = self.query(queries[0]) if queries and k > 0 else None
        rest = self.inner.search(queries, k) if self.inner else []
        return ([hit] if hit else []) + rest[: k - 1 if hit else k]
