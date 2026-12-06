"""Tests for common/schema.py. Run from the repo root: python -m pytest"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from common.schema import (
    MAX_VALUE_LENGTH,
    database_path,
    load_schemas,
    parse_schema,
    serialize_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIDER_TABLES = REPO_ROOT / "data" / "spider" / "tables.json"
SPIDER_DB_ROOT = REPO_ROOT / "data" / "spider" / "database"

# A small hand-made schema in the Spider tables.json format. Mixed-case names
# are used on purpose to test case handling. Singer_In_Concert has a
# composite primary key, written as a nested list the way BIRD does it.
FAKE_ENTRY = {
    "db_id": "fake_concerts",
    "table_names_original": ["Singer", "Concert", "Singer_In_Concert"],
    "column_names_original": [
        [-1, "*"],
        [0, "Singer_ID"],
        [0, "Name"],
        [0, "Country"],
        [1, "Concert_ID"],
        [1, "Singer_ID"],
        [1, "Year"],
        [2, "Concert_ID"],
        [2, "Singer_ID"],
    ],
    "column_types": [
        "text", "number", "text", "text", "number", "number", "number",
        "number", "number",
    ],
    "primary_keys": [1, 4, [7, 8]],
    "foreign_keys": [[5, 1], [7, 4], [8, 1]],
}


@pytest.fixture
def schema():
    return parse_schema(FAKE_ENTRY)


@pytest.fixture
def fake_db(tmp_path):
    """A tiny SQLite database that matches the Singer table of FAKE_ENTRY."""
    path = tmp_path / "fake_concerts.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE Singer (Singer_ID INTEGER, Name TEXT, Country TEXT)")
    conn.executemany(
        "INSERT INTO Singer VALUES (?, ?, ?)",
        [
            (1, "Alice", "France"),
            (2, "Bob", "France"),     # duplicate country
            (3, None, ""),            # NULL and empty string: both skipped
            (4, "x" * 100, "Japan"),  # long value: truncated
        ],
    )
    conn.commit()
    conn.close()
    return path


# --- loading ---------------------------------------------------------------


def test_load_schemas_parses_tables_columns_and_keys(tmp_path, schema):
    tables_json = tmp_path / "tables.json"
    tables_json.write_text(json.dumps([FAKE_ENTRY]), encoding="utf-8")

    schemas = load_schemas(tables_json)

    assert list(schemas) == ["fake_concerts"]
    loaded = schemas["fake_concerts"]
    assert loaded == schema
    assert [t.name for t in loaded.tables] == ["Singer", "Concert", "Singer_In_Concert"]
    # The "*" column is skipped.
    assert all(c.name != "*" for t in loaded.tables for c in t.columns)
    assert [c.name for c in loaded.tables[0].columns] == ["Singer_ID", "Name", "Country"]
    assert loaded.tables[0].columns[1].type == "text"
    assert loaded.tables[0].primary_key == ["Singer_ID"]
    assert len(loaded.foreign_keys) == 3
    fk = loaded.foreign_keys[0]
    assert (fk.from_table, fk.from_column, fk.to_table, fk.to_column) == (
        "Concert", "Singer_ID", "Singer", "Singer_ID",
    )


def test_composite_primary_key(schema):
    table = schema.table("Singer_In_Concert")
    assert table.primary_key == ["Concert_ID", "Singer_ID"]
    assert all(c.is_primary_key for c in table.columns)


def test_flat_primary_key_list_with_two_columns_of_same_table():
    # A composite key may also be written as separate ints, not a nested list.
    entry = dict(FAKE_ENTRY, primary_keys=[1, 4, 7, 8])
    table = parse_schema(entry).table("Singer_In_Concert")
    assert table.primary_key == ["Concert_ID", "Singer_ID"]


def test_lookups_are_case_insensitive(schema):
    assert schema.table("singer") is schema.table("SINGER") is schema.tables[0]
    assert schema.table("singer").column("NAME").name == "Name"
    assert schema.table("missing") is None
    assert schema.table("singer").column("missing") is None


def test_database_path():
    assert database_path("data/spider/database", "abc") == Path(
        "data/spider/database/abc/abc.sqlite"
    )


# --- serialization ---------------------------------------------------------


def test_default_format(schema):
    assert serialize_schema(schema) == (
        "Singer: Singer_ID, Name, Country"
        " | Concert: Concert_ID, Singer_ID, Year"
        " | Singer_In_Concert: Concert_ID, Singer_ID"
    )


def test_include_types(schema):
    assert serialize_schema(schema, include_types=True) == (
        "Singer: Singer_ID (number), Name (text), Country (text)"
        " | Concert: Concert_ID (number), Singer_ID (number), Year (number)"
        " | Singer_In_Concert: Concert_ID (number), Singer_ID (number)"
    )


def test_include_keys(schema):
    assert serialize_schema(schema, include_keys=True) == (
        "Singer: Singer_ID (primary key), Name, Country"
        " | Concert: Concert_ID (primary key), Singer_ID, Year"
        " | Singer_In_Concert: Concert_ID (primary key), Singer_ID (primary key)"
        " | foreign keys: Concert.Singer_ID = Singer.Singer_ID,"
        " Singer_In_Concert.Concert_ID = Concert.Concert_ID,"
        " Singer_In_Concert.Singer_ID = Singer.Singer_ID"
    )


def test_types_and_keys_share_one_annotation(schema):
    text = serialize_schema(schema, include_types=True, include_keys=True)
    assert text.startswith("Singer: Singer_ID (number, primary key), Name (text),")


def test_subset_filters_tables_and_columns_case_insensitively(schema):
    # Lowercase names, listed out of schema order on purpose.
    text = serialize_schema(schema, subset={"concert": ["year", "concert_id"], "SINGER": ["name"]})
    # Output keeps schema order and the original spelling of names.
    assert text == "Singer: Name | Concert: Concert_ID, Year"


def test_subset_none_or_empty_list_keeps_all_columns(schema):
    expected = "Concert: Concert_ID, Singer_ID, Year"
    assert serialize_schema(schema, subset={"Concert": None}) == expected
    assert serialize_schema(schema, subset={"Concert": []}) == expected


def test_subset_ignores_unknown_names(schema):
    text = serialize_schema(schema, subset={"Concert": ["Year", "nope"], "Ghost": ["x"]})
    assert text == "Concert: Year"


def test_subset_drops_foreign_keys_outside_the_subset(schema):
    # Concert.Singer_ID -> Singer.Singer_ID: both ends kept, so it is shown.
    # Singer_In_Concert is excluded, so its two foreign keys are dropped.
    text = serialize_schema(
        schema,
        include_keys=True,
        subset={"Singer": ["Singer_ID"], "Concert": ["Concert_ID", "Singer_ID"]},
    )
    assert text == (
        "Singer: Singer_ID (primary key)"
        " | Concert: Concert_ID (primary key), Singer_ID"
        " | foreign keys: Concert.Singer_ID = Singer.Singer_ID"
    )


def test_subset_drops_foreign_key_when_one_column_is_missing(schema):
    # Both tables are kept, but Singer.Singer_ID is not, so no foreign key.
    text = serialize_schema(
        schema, include_keys=True, subset={"Singer": ["Name"], "Concert": ["Singer_ID"]}
    )
    assert "foreign keys" not in text


def test_lowercase(schema):
    text = serialize_schema(schema, include_types=True, include_keys=True, lowercase=True)
    assert text == text.lower()
    assert text.startswith("singer: singer_id (number, primary key), name (text)")
    assert text.endswith("singer_in_concert.singer_id = singer.singer_id")


# --- sample values ---------------------------------------------------------


def test_sample_values(schema, fake_db):
    text = serialize_schema(
        schema, sample_values=2, db_path=fake_db, subset={"Singer": None}
    )
    assert text == (
        "Singer: Singer_ID [1, 2], Name [Alice, Bob], Country [France, Japan]"
    )


def test_sample_values_are_distinct_non_null_and_truncated(schema, fake_db):
    text = serialize_schema(
        schema, sample_values=10, db_path=fake_db, subset={"Singer": ["Name", "Country"]}
    )
    truncated = "x" * (MAX_VALUE_LENGTH - 3) + "..."
    assert text == f"Singer: Name [Alice, Bob, {truncated}], Country [France, Japan]"


def test_sample_values_keep_case_when_lowercasing(schema, fake_db):
    text = serialize_schema(
        schema, sample_values=1, db_path=fake_db, subset={"Singer": ["Country"]},
        lowercase=True,
    )
    assert text == "singer: country [France]"


def test_sample_values_with_types_and_keys(schema, fake_db):
    text = serialize_schema(
        schema, include_types=True, include_keys=True, sample_values=1,
        db_path=fake_db, subset={"Singer": ["Singer_ID"]},
    )
    assert text == "Singer: Singer_ID (number, primary key) [1]"


def test_sample_values_quote_awkward_identifiers(tmp_path):
    # A table name with a space and a double quote, and a column named after
    # a SQL keyword. Unquoted, these would break the query.
    table, column = 'my "odd" table', "select"
    entry = {
        "db_id": "odd",
        "table_names_original": [table],
        "column_names_original": [[-1, "*"], [0, column]],
        "column_types": ["text", "text"],
        "primary_keys": [],
        "foreign_keys": [],
    }
    path = tmp_path / "odd.sqlite"
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE "my ""odd"" table" ("select" TEXT)')
    conn.execute('INSERT INTO "my ""odd"" table" VALUES (\'hello\')')
    conn.commit()
    conn.close()

    text = serialize_schema(parse_schema(entry), sample_values=3, db_path=path)
    assert text == f"{table}: {column} [hello]"


def test_sample_values_skip_missing_tables_and_columns(schema, fake_db):
    # The fake DB has only the Singer table, so the Concert columns get no samples.
    text = serialize_schema(schema, sample_values=1, db_path=fake_db, subset={"Concert": None})
    assert text == "Concert: Concert_ID, Singer_ID, Year"


def test_sample_values_missing_database_does_not_crash(schema, tmp_path):
    text = serialize_schema(schema, sample_values=3, db_path=tmp_path / "nope.sqlite")
    assert text == serialize_schema(schema)


def test_sample_values_corrupt_database_does_not_crash(schema, tmp_path):
    path = tmp_path / "corrupt.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 10)
    text = serialize_schema(schema, sample_values=3, db_path=path)
    assert text == serialize_schema(schema)


def test_sample_values_open_database_read_only(schema, fake_db):
    before = fake_db.read_bytes()
    serialize_schema(schema, sample_values=3, db_path=fake_db)
    assert fake_db.read_bytes() == before


def test_sample_values_without_db_path_raises(schema):
    with pytest.raises(ValueError):
        serialize_schema(schema, sample_values=3)


# --- real Spider data (skipped if not downloaded) --------------------------


@pytest.mark.skipif(not SPIDER_TABLES.exists(), reason="data/spider/tables.json not found")
def test_real_spider_tables():
    schemas = load_schemas(SPIDER_TABLES)
    assert len(schemas) > 100

    # Every schema serializes with all text options turned on.
    for schema in schemas.values():
        text = serialize_schema(schema, include_types=True, include_keys=True)
        assert text.count(": ") >= len(schema.tables)

    schema = schemas["concert_singer"]
    assert [t.name for t in schema.tables] == [
        "stadium", "singer", "concert", "singer_in_concert",
    ]
    assert "foreign keys: " in serialize_schema(schema, include_keys=True)

    db_file = database_path(SPIDER_DB_ROOT, "concert_singer")
    if db_file.exists():
        text = serialize_schema(schema, sample_values=2, db_path=db_file)
        assert "[" in text
