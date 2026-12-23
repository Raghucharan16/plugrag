"""Sources: turn files, CSVs and databases into Documents.

Structured data needs care (book ch. 2, "RAG for Structured Data"): a CSV row
on its own is just numbers, so each row becomes a sentence-like record that
repeats the column names, and keeps the raw values in metadata for filtering.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from .core import Document
from .registry import register

_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}


@register("source", "files")
class FileSource:
    """Text, Markdown and PDF files from a path (file or directory, recursive)."""

    def __init__(self, path: str, glob: str = "**/*", encoding: str = "utf-8"):
        self.path = Path(path)
        self.glob = glob
        self.encoding = encoding

    def _files(self) -> list[Path]:
        if self.path.is_file():
            return [self.path]
        return sorted(p for p in self.path.glob(self.glob) if p.is_file())

    def load(self) -> list[Document]:
        docs = []
        for p in self._files():
            suffix = p.suffix.lower()
            if suffix in _TEXT_SUFFIXES:
                text = p.read_text(encoding=self.encoding, errors="replace")
            elif suffix == ".pdf":
                text = _read_pdf(p)
            else:
                continue
            if text.strip():
                docs.append(Document(text=text, id=str(p), metadata={"source": str(p), "title": p.stem}))
        return docs


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("reading PDFs needs `pip install plugrag[pdf]`") from e
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def row_to_text(row: dict[str, object], table: str) -> str:
    fields = "; ".join(f"{k}: {v}" for k, v in row.items() if v not in (None, ""))
    return f"{table} record. {fields}."


@register("source", "csv")
class CSVSource:
    """One Document per row: ``"<name> record. col: value; col: value."``"""

    def __init__(self, path: str, name: str | None = None, id_column: str | None = None,
                 encoding: str = "utf-8-sig"):
        self.path = Path(path)
        self.name = name or self.path.stem
        self.id_column = id_column
        self.encoding = encoding

    def load(self) -> list[Document]:
        with self.path.open(newline="", encoding=self.encoding) as f:
            rows = list(csv.DictReader(f))
        docs = []
        for i, row in enumerate(rows):
            rid = row.get(self.id_column) if self.id_column else None
            docs.append(Document(
                text=row_to_text(row, self.name),
                id=f"{self.path}#{rid if rid else i}",
                metadata={"source": str(self.path), "table": self.name, "row": row, "title": self.name},
            ))
        return docs


@register("source", "sql")
class SQLSource:
    """A database: one Document per table describing its schema, plus
    (optionally) up to ``max_rows`` rows per table as records.

    Accepts a SQLite path, or any SQLAlchemy URL (``pip install plugrag[sql]``).
    The connection is only read from.
    """

    def __init__(self, url: str, tables: list[str] | None = None, max_rows: int = 0):
        self.url = url
        self.tables = tables
        self.max_rows = max_rows

    def load(self) -> list[Document]:
        if "://" not in self.url or self.url.startswith("sqlite"):
            return self._load_sqlite(self.url.removeprefix("sqlite:///"))
        return self._load_sqlalchemy()

    def _schema_doc(self, table: str, columns: list[tuple[str, str]], fks: list[str]) -> Document:
        cols = ", ".join(f"{n} ({t})" for n, t in columns)
        text = f"Table {table}. Columns: {cols}."
        if fks:
            text += " Foreign keys: " + "; ".join(fks) + "."
        return Document(text=text, id=f"{self.url}#schema:{table}",
                        metadata={"source": self.url, "table": table, "kind": "schema", "title": f"table {table}"})

    def _row_docs(self, table: str, rows: list[dict]) -> list[Document]:
        return [Document(text=row_to_text(r, table), id=f"{self.url}#{table}:{i}",
                         metadata={"source": self.url, "table": table, "kind": "row", "row": r, "title": table})
                for i, r in enumerate(rows)]

    def _load_sqlite(self, path: str) -> list[Document]:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            names = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            docs = []
            for t in names:
                if self.tables and t not in self.tables:
                    continue
                q = '"' + t.replace('"', '""') + '"'
                cols = [(r["name"], r["type"] or "ANY") for r in con.execute(f"PRAGMA table_info({q})")]
                fks = [f"{r['from']} -> {r['table']}.{r['to']}" for r in con.execute(f"PRAGMA foreign_key_list({q})")]
                docs.append(self._schema_doc(t, cols, fks))
                if self.max_rows:
                    rows = [dict(r) for r in con.execute(f"SELECT * FROM {q} LIMIT ?", (self.max_rows,))]
                    docs.extend(self._row_docs(t, rows))
            return docs
        finally:
            con.close()

    def _load_sqlalchemy(self) -> list[Document]:  # pragma: no cover - needs a server
        try:
            import sqlalchemy as sa
        except ImportError as e:
            raise ImportError("non-SQLite databases need `pip install plugrag[sql]`") from e
        engine = sa.create_engine(self.url)
        insp = sa.inspect(engine)
        docs = []
        with engine.connect() as conn:
            for t in insp.get_table_names():
                if self.tables and t not in self.tables:
                    continue
                cols = [(c["name"], str(c["type"])) for c in insp.get_columns(t)]
                fks = [f"{', '.join(fk['constrained_columns'])} -> {fk['referred_table']}."
                       f"{', '.join(fk['referred_columns'])}" for fk in insp.get_foreign_keys(t)]
                docs.append(self._schema_doc(t, cols, fks))
                if self.max_rows:
                    table = sa.Table(t, sa.MetaData(), autoload_with=engine)
                    rows = [dict(r._mapping) for r in conn.execute(sa.select(table).limit(self.max_rows))]
                    docs.extend(self._row_docs(t, rows))
        return docs
