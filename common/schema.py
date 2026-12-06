"""Schema loading and serialization shared by all text-to-SQL approaches.

Spider and BIRD describe databases in the same "tables.json" format. This
module parses that format into small dataclasses and turns a schema into the
flat text that models see as input, for example::

    singer: singer_id, name, country | concert: concert_id, singer_id

Typical use::

    from common.schema import load_schemas, serialize_schema, database_path

    schemas = load_schemas("data/spider/tables.json")
    schema = schemas["concert_singer"]
    text = serialize_schema(
        schema,
        include_types=True,
        include_keys=True,
        sample_values=3,
        db_path=database_path("data/spider/database", "concert_singer"),
    )

Every approach should build its schema text through :func:`serialize_schema`,
so a format change only has to be made here.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

logger = logging.getLogger(__name__)

# Sample values longer than this are cut off and end with "...".
MAX_VALUE_LENGTH = 30

TABLE_SEPARATOR = " | "


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Column:
    """One column of a table.

    Attributes:
        name: Column name as stored in the database (``column_names_original``).
        type: Column type from ``column_types``, e.g. ``"text"`` or ``"number"``.
        table: Name of the table this column belongs to.
        is_primary_key: True if the column is part of its table's primary key.
    """

    name: str
    type: str
    table: str
    is_primary_key: bool = False


@dataclass
class Table:
    """One table and its columns, in the order the dataset lists them.

    Attributes:
        name: Table name as stored in the database (``table_names_original``).
        columns: The table's columns. The special ``*`` column is not included.
        primary_key: Names of the primary key columns. Holds more than one
            name when the key is composite, and is empty if there is no key.
    """

    name: str
    columns: list[Column] = field(default_factory=list)
    primary_key: list[str] = field(default_factory=list)

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` (case-insensitive), or None."""
        lowered = name.lower()
        for col in self.columns:
            if col.name.lower() == lowered:
                return col
        return None


@dataclass
class ForeignKey:
    """A foreign key: ``from_table.from_column`` references ``to_table.to_column``."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str


@dataclass
class Schema:
    """The full schema of one database.

    Attributes:
        db_id: Database id, as used in the ``db_id`` field of the dataset.
        tables: The tables, in dataset order.
        foreign_keys: All foreign key relations in the database.
    """

    db_id: str
    tables: list[Table] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def table(self, name: str) -> Table | None:
        """Return the table called ``name`` (case-insensitive), or None."""
        lowered = name.lower()
        for tbl in self.tables:
            if tbl.name.lower() == lowered:
                return tbl
        return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_schemas(tables_json_path: str | Path) -> dict[str, Schema]:
    """Load every schema from a Spider/BIRD-format ``tables.json`` file.

    Args:
        tables_json_path: Path to the file, e.g. ``data/spider/tables.json``
            or ``data/bird/dev/dev_tables.json``.

    Returns:
        A dict that maps each ``db_id`` to its :class:`Schema`.
    """
    with open(tables_json_path, encoding="utf-8") as f:
        entries = json.load(f)
    return {entry["db_id"]: parse_schema(entry) for entry in entries}


def parse_schema(entry: Mapping) -> Schema:
    """Parse one entry of a ``tables.json`` file into a :class:`Schema`.

    In the raw format, columns, primary keys, and foreign keys all refer to
    columns by their position in ``column_names_original``. Position 0 is the
    special ``[-1, "*"]`` column, which is skipped here. Each item in
    ``primary_keys`` is either one column index or a list of indices (a
    composite key). Each item in ``foreign_keys`` is a pair
    ``[from_index, to_index]``.
    """
    tables = [Table(name=name) for name in entry["table_names_original"]]

    # Map raw column index -> Column so keys can be resolved below.
    columns_by_index: dict[int, Column] = {}
    for index, ((table_index, column_name), column_type) in enumerate(
        zip(entry["column_names_original"], entry["column_types"])
    ):
        if table_index < 0:  # the special "*" column
            continue
        table = tables[table_index]
        column = Column(name=column_name, type=column_type, table=table.name)
        table.columns.append(column)
        columns_by_index[index] = column

    for key in entry.get("primary_keys", []):
        indices = key if isinstance(key, list) else [key]
        for index in indices:
            column = columns_by_index[index]
            column.is_primary_key = True
            table = next(t for t in tables if t.name == column.table)
            if column.name not in table.primary_key:
                table.primary_key.append(column.name)

    foreign_keys = []
    for from_index, to_index in entry.get("foreign_keys", []):
        src, dst = columns_by_index[from_index], columns_by_index[to_index]
        foreign_keys.append(ForeignKey(src.table, src.name, dst.table, dst.name))

    return Schema(db_id=entry["db_id"], tables=tables, foreign_keys=foreign_keys)


def database_path(db_root: str | Path, db_id: str) -> Path:
    """Return the SQLite file path for ``db_id`` under ``db_root``.

    Spider and BIRD both store databases as ``<db_root>/<db_id>/<db_id>.sqlite``.
    Only ``db_root`` differs: ``data/spider/database`` for Spider, and
    ``data/bird/train/train_databases`` or ``data/bird/dev/dev_databases``
    for BIRD.
    """
    return Path(db_root) / db_id / f"{db_id}.sqlite"


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def serialize_schema(
    schema: Schema,
    include_types: bool = False,
    include_keys: bool = False,
    sample_values: int = 0,
    db_path: str | Path | None = None,
    subset: Mapping[str, Sequence[str] | None] | None = None,
    lowercase: bool = False,
) -> str:
    """Turn a schema into a single line of text to use as model input.

    The default format puts each table on its own segment, separated by
    ``" | "``::

        table1: col1, col2 | table2: col1, col2

    Each option adds an annotation after the column name, in this order::

        col1 (number, primary key) [1, 2, 3]

    Args:
        schema: The schema to serialize.
        include_types: Show each column's type, e.g. ``col1 (text)``.
        include_keys: Mark primary key columns with ``primary key``, and add a
            final segment ``foreign keys: t1.a = t2.b, ...`` if the shown part
            of the schema has any foreign keys.
        sample_values: Show up to this many distinct non-null, non-empty
            example values per column, e.g. ``col1 [val1, val2]``. Values are
            read from ``db_path``. If the database cannot be opened or a
            column cannot be read, the samples are left out instead of
            raising an error.
        db_path: Path to the database's SQLite file. Required when
            ``sample_values > 0``.
        subset: If given, serialize only these tables and columns, as
            ``{table_name: [column_name, ...]}``. Matching is case-insensitive.
            A table mapped to ``None`` or an empty list keeps all of its
            columns. Names that don't exist in the schema are ignored.
            Tables and columns stay in schema order, whatever order the
            subset uses. A foreign key is shown only if both of its columns
            are kept.
        lowercase: Lowercase table names, column names, and types. Sample
            values keep their case, because a model may copy them into SQL
            string literals, and SQLite string comparison is case-sensitive.

    Returns:
        The serialized schema string.

    Raises:
        ValueError: If ``sample_values > 0`` but ``db_path`` is None.
    """
    if sample_values > 0 and db_path is None:
        raise ValueError("sample_values > 0 requires db_path")

    def fmt(name: str) -> str:
        return name.lower() if lowercase else name

    selected = _select_columns(schema, subset)

    connection = None
    if sample_values > 0:
        connection = _open_read_only(db_path)

    try:
        segments = []
        for table, columns in selected:
            parts = []
            for column in columns:
                text = fmt(column.name)

                annotations = []
                if include_types:
                    annotations.append(fmt(column.type))
                if include_keys and column.is_primary_key:
                    annotations.append("primary key")
                if annotations:
                    text += f" ({', '.join(annotations)})"

                if connection is not None:
                    values = _sample_column_values(
                        connection, table.name, column.name, sample_values
                    )
                    if values:
                        text += f" [{', '.join(values)}]"

                parts.append(text)
            segments.append(f"{fmt(table.name)}: {', '.join(parts)}")
    finally:
        if connection is not None:
            connection.close()

    if include_keys:
        kept = {
            (table.name.lower(), column.name.lower())
            for table, columns in selected
            for column in columns
        }
        relations = [
            f"{fmt(fk.from_table)}.{fmt(fk.from_column)} = "
            f"{fmt(fk.to_table)}.{fmt(fk.to_column)}"
            for fk in schema.foreign_keys
            if (fk.from_table.lower(), fk.from_column.lower()) in kept
            and (fk.to_table.lower(), fk.to_column.lower()) in kept
        ]
        if relations:
            segments.append(f"foreign keys: {', '.join(relations)}")

    return TABLE_SEPARATOR.join(segments)


def _select_columns(
    schema: Schema, subset: Mapping[str, Sequence[str] | None] | None
) -> list[tuple[Table, list[Column]]]:
    """Return (table, columns) pairs to serialize, in schema order.

    With no subset, every table and column is returned. With a subset, only
    the listed tables and columns are returned (matched case-insensitively).
    """
    if subset is None:
        return [(table, list(table.columns)) for table in schema.tables]

    wanted: dict[str, set[str] | None] = {}
    for table_name, column_names in subset.items():
        wanted[table_name.lower()] = (
            {name.lower() for name in column_names} if column_names else None
        )

    selected = []
    for table in schema.tables:
        key = table.name.lower()
        if key not in wanted:
            continue
        column_filter = wanted[key]
        columns = [
            column
            for column in table.columns
            if column_filter is None or column.name.lower() in column_filter
        ]
        if columns:
            selected.append((table, columns))
    return selected


# ---------------------------------------------------------------------------
# Sample values from SQLite
# ---------------------------------------------------------------------------


def _open_read_only(db_path: str | Path) -> sqlite3.Connection | None:
    """Open a SQLite file read-only. Return None if it can't be opened."""
    path = Path(db_path)
    if not path.is_file():
        logger.warning("Database not found, skipping sample values: %s", path)
        return None
    try:
        # mode=ro: SQLite refuses all writes. as_uri() also takes care of
        # spaces and backslashes in Windows paths.
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        # Some Spider/BIRD databases hold text that isn't valid UTF-8.
        connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        return connection
    except sqlite3.Error as exc:
        logger.warning("Could not open %s, skipping sample values: %s", path, exc)
        return None


def _quote_identifier(name: str) -> str:
    """Quote a table or column name for SQLite (handles spaces, quotes, keywords)."""
    return '"' + name.replace('"', '""') + '"'


def _sample_column_values(
    connection: sqlite3.Connection, table: str, column: str, limit: int
) -> list[str]:
    """Return up to ``limit`` distinct non-null, non-empty values of a column.

    Values are turned into strings, whitespace is collapsed, and anything
    longer than :data:`MAX_VALUE_LENGTH` is cut off. BLOB values are skipped.
    If the query fails, an empty list is returned.
    """
    col, tbl = _quote_identifier(column), _quote_identifier(table)
    # No ORDER BY: with it, SQLite would have to scan the whole column, which
    # is slow on large BIRD tables. Without it, SQLite returns the values in
    # storage order, which in practice is the same every run.
    query = (
        f"SELECT DISTINCT {col} FROM {tbl} "
        f"WHERE {col} IS NOT NULL AND CAST({col} AS TEXT) != '' "
        f"LIMIT ?"
    )
    try:
        rows = connection.execute(query, (limit,)).fetchall()
    except sqlite3.Error as exc:
        logger.debug("Skipping sample values for %s.%s: %s", table, column, exc)
        return []

    values = []
    for (value,) in rows:
        if isinstance(value, bytes):
            continue
        values.append(_truncate(" ".join(str(value).split())))
    return values


def _truncate(text: str, max_length: int = MAX_VALUE_LENGTH) -> str:
    """Cut ``text`` to at most ``max_length`` characters, ending with "..." if cut."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Run from the repo root:  python -m common.schema
    data_root = Path("data/spider")
    example_db = "concert_singer"

    schemas = load_schemas(data_root / "tables.json")
    schema = schemas[example_db]
    db_file = database_path(data_root / "database", example_db)

    print(f"Loaded {len(schemas)} schemas. Example: {example_db}\n")
    print("Default:")
    print(serialize_schema(schema), "\n")
    print("With types and keys:")
    print(serialize_schema(schema, include_types=True, include_keys=True), "\n")
    print("With types, keys, and 3 sample values:")
    print(
        serialize_schema(
            schema,
            include_types=True,
            include_keys=True,
            sample_values=3,
            db_path=db_file,
        ),
        "\n",
    )
    print("Subset (singer + singer_in_concert), lowercase, with keys:")
    print(
        serialize_schema(
            schema,
            include_keys=True,
            subset={"singer": ["Singer_ID", "Name"], "singer_in_concert": None},
            lowercase=True,
        )
    )
