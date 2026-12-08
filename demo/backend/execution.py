"""Run SQL for the demo: read-only, with a timeout and a row cap.

Queries run through :func:`eval.sql_exec.execute_sql`, which opens the
database read-only and stops a query after a timeout. On top of that,
:func:`check_read_only` accepts only a single SELECT (or WITH ... SELECT)
statement, so user-edited SQL can't run PRAGMA, ATTACH, or anything else.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from eval.sql_exec import execute_sql

_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_FIRST_WORD = re.compile(r"^\s*\(*\s*([A-Za-z]+)")
_FORBIDDEN = re.compile(r"\b(attach|detach|pragma|vacuum|load_extension|readfile|writefile)\b", re.IGNORECASE)


class UnsafeQuery(ValueError):
    """The SQL is not a single read-only SELECT/WITH query."""


def check_read_only(sql: str) -> str:
    """Return ``sql`` without a trailing semicolon if it is a single SELECT or WITH query.

    Raises:
        UnsafeQuery: with a message for the user, otherwise.
    """
    text = (sql or "").strip()
    if not text:
        raise UnsafeQuery("The query is empty.")
    text = text.rstrip().rstrip(";").rstrip()

    code = _COMMENT.sub(" ", text)
    match = _FIRST_WORD.match(code)
    if not match or match.group(1).lower() not in ("select", "with"):
        raise UnsafeQuery("Only SELECT queries can be run (a single SELECT or WITH ... SELECT statement).")
    if ";" in _strip_literals(code):
        raise UnsafeQuery("Only one statement can be run at a time.")
    if _FORBIDDEN.search(_strip_literals(code)):
        raise UnsafeQuery("This query uses a command that isn't allowed in the demo.")

    try:
        statements = [s for s in sqlglot.parse(text, read="sqlite") if s is not None]
    except SqlglotError:
        # Leave syntax errors to SQLite, whose message the user will see.
        return text
    if len(statements) != 1:
        raise UnsafeQuery("Only one statement can be run at a time.")
    if not isinstance(statements[0], exp.Query):
        raise UnsafeQuery("Only SELECT queries can be run (a single SELECT or WITH ... SELECT statement).")
    return text


def _strip_literals(code: str) -> str:
    """``code`` with quoted strings and identifiers blanked out."""
    return re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]", "''", code)


@dataclass
class QueryResult:
    ok: bool
    error: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    total_rows: int = 0
    total_exact: bool = True
    truncated: bool = False
    execution_ms: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": len(self.rows),
            "total_rows": self.total_rows,
            "total_exact": self.total_exact,
            "truncated": self.truncated,
            "execution_ms": round(self.execution_ms, 1),
        }


def json_value(value: Any) -> Any:
    """A SQLite value as something JSON can carry."""
    if isinstance(value, bytes):
        return f"<blob, {len(value)} bytes>"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def column_names(db_path: str, sql: str, timeout: float, width: int) -> list[str]:
    """The result column names of ``sql`` (execute_sql returns rows only)."""
    conn = None
    try:
        conn = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
        start = time.time()
        conn.set_progress_handler(lambda: 1 if time.time() - start > timeout else 0, 10000)
        cursor = conn.execute(sql)
        if cursor.description:
            return [d[0] for d in cursor.description]
    except Exception:  # noqa: BLE001 - only the names are lost, the rows are fine
        pass
    finally:
        if conn is not None:
            conn.close()
    return [f"column_{i + 1}" for i in range(width)]


def run_query(
    db_path: str, sql: str, timeout: float, row_cap: int, count_limit: int
) -> QueryResult:
    """Run one query. Returns the first ``row_cap`` rows and the total row count.

    Rows are counted up to ``count_limit``; past that the total is a lower
    bound (``total_exact`` False), which keeps memory bounded on large tables.
    """
    start = time.perf_counter()
    rows, error = execute_sql(db_path, sql, timeout=timeout, max_rows=count_limit + 1)
    elapsed = (time.perf_counter() - start) * 1000
    if error is not None:
        return QueryResult(ok=False, error=error, execution_ms=elapsed)

    total_exact = len(rows) <= count_limit
    total = min(len(rows), count_limit)
    shown = rows[:row_cap]
    width = len(shown[0]) if shown else 0
    columns = column_names(db_path, sql, timeout, width)
    return QueryResult(
        ok=True,
        columns=columns,
        rows=[[json_value(v) for v in row] for row in shown],
        total_rows=total,
        total_exact=total_exact,
        truncated=total > len(shown) or not total_exact,
        execution_ms=elapsed,
    )
