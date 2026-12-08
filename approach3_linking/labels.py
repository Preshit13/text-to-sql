"""Schema linking labels: which tables and columns a gold SQL query uses.

The linking classifier is trained to predict, for each table and column of a
database, whether the question needs it. The labels come from the gold SQL:
a table or column is positive if the query refers to it, and negative
otherwise.

Typical use::

    from common.schema import load_schemas
    from approach3_linking.labels import extract_links

    schemas = load_schemas("data/spider/tables.json")
    links = extract_links(
        "SELECT T2.name FROM singer_in_concert AS T1 JOIN singer AS T2 "
        "ON T1.singer_id = T2.singer_id",
        schemas["concert_singer"],
    )
    links.tables   # ['singer', 'singer_in_concert']
    links.columns  # [('singer', 'Singer_ID'), ('singer', 'Name'),
                   #  ('singer_in_concert', 'Singer_ID')]

Names in the result use the schema's own spelling (``table_names_original``
and ``column_names_original``), whatever case the SQL uses, so they can be
compared directly with :class:`common.schema.Schema` entries.

Run ``python -m approach3_linking.labels --help`` to check label extraction
over a whole dataset file.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

from common.schema import Column, Schema, Table


@dataclass
class Links:
    """The tables and columns a query uses, in schema order.

    Attributes:
        tables: Names of the tables the query reads from.
        columns: ``(table, column)`` pairs the query refers to. A table can
            appear in ``tables`` with no columns, e.g. for
            ``SELECT count(*) FROM singer``.
    """

    tables: list[str] = field(default_factory=list)
    columns: list[tuple[str, str]] = field(default_factory=list)


def extract_links(sql: str, schema: Schema) -> Links:
    """Find the tables and columns of ``schema`` that ``sql`` refers to.

    Table aliases (``singer AS T1``) are resolved separately in each
    subquery, so the same alias can mean different tables in different
    parts of the query. An unqualified column is matched to a table of its
    own subquery first, then to the tables of the enclosing queries (for
    correlated subqueries).

    Anything that doesn't match the schema is ignored: aliases of computed
    values, ``*``, and double-quoted string literals, which SQLite (and so
    the parser) treats as identifiers. A string literal that happens to
    equal a column name is counted as that column, so labels can rarely
    include one extra column.

    Args:
        sql: The gold SQL query, in SQLite syntax.
        schema: The schema of the database the query runs on.

    Returns:
        The linked tables and columns, in schema order.

    Raises:
        ValueError: If the query can't be parsed.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        scopes = traverse_scope(tree)
    except SqlglotError as exc:
        raise ValueError(f"Could not parse SQL: {sql!r}") from exc

    tables: set[str] = set()
    columns: set[tuple[str, str]] = set()
    seen: set[int] = set()

    # traverse_scope lists inner subqueries before the queries around them.
    # An outer scope also lists columns its correlated subqueries refer to,
    # so each column node is resolved once, from the innermost scope.
    for scope in scopes:
        for table in _scope_tables(scope, schema).values():
            tables.add(table.name)
        # scope.columns leaves out unqualified columns in HAVING, because
        # they could be select aliases, e.g. bikes_available in
        # "HAVING avg(bikes_available) > 10". Add them back; an alias simply
        # doesn't match the schema and is ignored. Columns of subqueries
        # inside HAVING were already seen in their own, inner scope.
        having = scope.expression.args.get("having")
        having_columns = list(having.find_all(exp.Column)) if having else []
        for node in scope.columns + having_columns:
            if id(node) in seen:
                continue
            seen.add(id(node))
            column = _resolve_column(node, scope, schema)
            if column is not None:
                tables.add(column.table)
                columns.add((column.table, column.name))

    return Links(
        tables=[t.name for t in schema.tables if t.name in tables],
        columns=[
            (t.name, c.name)
            for t in schema.tables
            for c in t.columns
            if (t.name, c.name) in columns
        ],
    )


def _scope_tables(scope: Scope, schema: Schema) -> dict[str, Table]:
    """Map each alias in ``scope`` (lowercased) to the schema table it names.

    Sources that are subqueries, CTEs, or tables not in the schema are left out.
    """
    tables = {}
    for alias, source in scope.sources.items():
        if isinstance(source, exp.Table):
            table = schema.table(source.name)
            if table is not None:
                tables[alias.lower()] = table
    return tables


def _resolve_column(node: exp.Column, scope: Scope, schema: Schema) -> Column | None:
    """Return the schema column that ``node`` refers to, or None."""
    if node.name == "*":
        return None
    qualifier = node.table.lower()

    current: Scope | None = scope
    while current is not None:
        tables = _scope_tables(current, schema)
        if qualifier:
            if qualifier in tables:
                return tables[qualifier].column(node.name)
            if qualifier in {alias.lower() for alias in current.sources}:
                # The alias names a subquery: its columns are resolved there.
                return None
        else:
            matches = [t.column(node.name) for t in tables.values()]
            matches = [c for c in matches if c is not None]
            if matches:
                # Valid SQLite never leaves this ambiguous; take the first.
                return matches[0]
        current = current.parent
    return None


# ---------------------------------------------------------------------------
# Command line: check label extraction over a dataset file
# ---------------------------------------------------------------------------


def _load_examples(path: Path) -> list[dict]:
    """Load examples from a JSON list (Spider/BIRD) or a JSONL file (shared format)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _gold_sql(example: dict) -> str:
    """Return the gold SQL of an example in Spider, BIRD, or shared format."""
    for key in ("gold_sql", "query", "SQL"):
        if key in example:
            return example[key]
    raise KeyError("example has no gold_sql, query, or SQL field")


def main(argv: list[str] | None = None) -> None:
    from common.schema import load_schemas

    parser = argparse.ArgumentParser(
        description="Extract linking labels for every example and report how many fail."
    )
    parser.add_argument("--tables", required=True, type=Path, help="tables.json for the dataset")
    parser.add_argument(
        "--examples", required=True, type=Path,
        help="examples file: Spider/BIRD JSON, or shared-format JSONL",
    )
    parser.add_argument("--show-failures", type=int, default=5, help="how many failures to print")
    args = parser.parse_args(argv)

    schemas = load_schemas(args.tables)
    examples = _load_examples(args.examples)

    failures = []
    num_tables = num_columns = 0
    for example in examples:
        sql = _gold_sql(example)
        try:
            links = extract_links(sql, schemas[example["db_id"]])
        except ValueError as exc:
            failures.append(str(exc))
            continue
        num_tables += len(links.tables)
        num_columns += len(links.columns)

    ok = len(examples) - len(failures)
    print(f"{ok}/{len(examples)} examples parsed")
    if ok:
        print(f"average linked tables: {num_tables / ok:.2f}, columns: {num_columns / ok:.2f}")
    for message in failures[: args.show_failures]:
        print("FAILED:", message)


if __name__ == "__main__":
    main()
