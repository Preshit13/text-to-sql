"""Tests for approach3_linking/labels.py. Run from the repo root: python -m pytest"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from approach3_linking.labels import extract_links, main
from common.schema import load_schemas, parse_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIDER_TABLES = REPO_ROOT / "data" / "spider" / "tables.json"
SPIDER_DEV = REPO_ROOT / "data" / "spider" / "dev.json"

# A small schema in tables.json format. Mixed-case names test that the
# results use the schema's spelling, whatever case the SQL uses.
ENTRY = {
    "db_id": "concerts",
    "table_names_original": ["Singer", "Concert", "Singer_In_Concert", "Stadium"],
    "column_names_original": [
        [-1, "*"],
        [0, "Singer_ID"],
        [0, "Name"],
        [0, "Age"],
        [1, "Concert_ID"],
        [1, "Stadium_ID"],
        [1, "Year"],
        [2, "Concert_ID"],
        [2, "Singer_ID"],
        [3, "Stadium_ID"],
        [3, "Name"],
        [3, "Free Seats (Total)"],
    ],
    "column_types": ["text"] + ["number"] * 11,
    "primary_keys": [1, 4, [7, 8], 9],
    "foreign_keys": [[5, 9], [7, 4], [8, 1]],
}


@pytest.fixture
def schema():
    return parse_schema(ENTRY)


def test_single_table_unqualified_columns(schema):
    links = extract_links("SELECT name FROM singer WHERE age > 30", schema)
    assert links.tables == ["Singer"]
    assert links.columns == [("Singer", "Name"), ("Singer", "Age")]


def test_count_star_links_table_without_columns(schema):
    links = extract_links("SELECT count(*) FROM singer", schema)
    assert links.tables == ["Singer"]
    assert links.columns == []


def test_aliases_in_join_are_resolved(schema):
    sql = (
        "SELECT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 "
        "ON T1.singer_id = T2.singer_id"
    )
    links = extract_links(sql, schema)
    assert links.tables == ["Singer", "Singer_In_Concert"]
    assert links.columns == [
        ("Singer", "Singer_ID"),
        ("Singer", "Name"),
        ("Singer_In_Concert", "Singer_ID"),
    ]


def test_results_are_in_schema_order_not_query_order(schema):
    sql = "SELECT T1.name, T2.age FROM stadium AS T1 JOIN singer AS T2"
    links = extract_links(sql, schema)
    assert links.tables == ["Singer", "Stadium"]
    assert links.columns == [("Singer", "Age"), ("Stadium", "Name")]


def test_unqualified_column_goes_to_the_table_that_has_it(schema):
    sql = "SELECT year FROM concert JOIN stadium ON concert.stadium_id = stadium.stadium_id"
    links = extract_links(sql, schema)
    assert ("Concert", "Year") in links.columns
    assert ("Stadium", "Year") not in links.columns


def test_same_alias_in_subquery_means_a_different_table(schema):
    sql = (
        "SELECT T1.name FROM singer AS T1 WHERE T1.singer_id IN "
        "(SELECT T1.singer_id FROM singer_in_concert AS T1)"
    )
    links = extract_links(sql, schema)
    assert links.tables == ["Singer", "Singer_In_Concert"]
    assert links.columns == [
        ("Singer", "Singer_ID"),
        ("Singer", "Name"),
        ("Singer_In_Concert", "Singer_ID"),
    ]


def test_correlated_subquery_column_resolves_to_outer_table(schema):
    sql = (
        "SELECT name FROM singer AS S WHERE EXISTS "
        "(SELECT 1 FROM singer_in_concert AS C WHERE C.singer_id = S.singer_id AND age > 3)"
    )
    links = extract_links(sql, schema)
    assert ("Singer", "Age") in links.columns
    assert ("Singer", "Singer_ID") in links.columns
    assert ("Singer_In_Concert", "Singer_ID") in links.columns


def test_derived_table_columns_come_from_the_inner_query(schema):
    sql = "SELECT a.n FROM (SELECT name AS n FROM singer) AS a"
    links = extract_links(sql, schema)
    assert links.tables == ["Singer"]
    assert links.columns == [("Singer", "Name")]


def test_select_alias_and_star_are_ignored(schema):
    sql = "SELECT T1.*, count(*) AS cnt FROM singer AS T1 GROUP BY T1.age ORDER BY cnt"
    links = extract_links(sql, schema)
    assert links.columns == [("Singer", "Age")]


def test_unqualified_column_in_having_aggregate(schema):
    sql = (
        "SELECT concert_id FROM singer_in_concert GROUP BY concert_id "
        "HAVING count(DISTINCT singer_id) > 1"
    )
    links = extract_links(sql, schema)
    assert links.columns == [
        ("Singer_In_Concert", "Concert_ID"),
        ("Singer_In_Concert", "Singer_ID"),
    ]


def test_select_alias_in_having_is_ignored(schema):
    sql = "SELECT name, count(*) AS cnt FROM singer GROUP BY name HAVING cnt > 1"
    links = extract_links(sql, schema)
    assert links.columns == [("Singer", "Name")]


def test_union_collects_both_sides(schema):
    links = extract_links("SELECT name FROM singer UNION SELECT name FROM stadium", schema)
    assert links.tables == ["Singer", "Stadium"]
    assert links.columns == [("Singer", "Name"), ("Stadium", "Name")]


def test_double_quoted_string_literal_is_not_a_column(schema):
    # Spider often writes string literals in double quotes.
    links = extract_links('SELECT age FROM singer WHERE name = "Bob"', schema)
    assert links.columns == [("Singer", "Name"), ("Singer", "Age")]


def test_quoted_column_names_with_spaces(schema):
    # BIRD quotes column names that contain spaces and punctuation.
    links = extract_links("SELECT `Free Seats (Total)` FROM stadium", schema)
    assert links.columns == [("Stadium", "Free Seats (Total)")]


def test_case_insensitive_names(schema):
    links = extract_links("SELECT NAME FROM SINGER", schema)
    assert links.tables == ["Singer"]
    assert links.columns == [("Singer", "Name")]


def test_unknown_names_are_ignored(schema):
    links = extract_links("SELECT foo FROM singer JOIN missing_table", schema)
    assert links.tables == ["Singer"]
    assert links.columns == []


def test_unparsable_sql_raises_value_error(schema):
    with pytest.raises(ValueError):
        extract_links("SELECT FROM WHERE (", schema)


def test_command_line_reports_counts(tmp_path, capsys):
    tables = tmp_path / "tables.json"
    tables.write_text(json.dumps([ENTRY]), encoding="utf-8")
    examples = tmp_path / "examples.jsonl"
    examples.write_text(
        "\n".join(
            json.dumps({"db_id": "concerts", "gold_sql": sql})
            for sql in ["SELECT name FROM singer", "SELECT FROM WHERE ("]
        ),
        encoding="utf-8",
    )
    main(["--tables", str(tables), "--examples", str(examples)])
    out = capsys.readouterr().out
    assert "1/2 examples parsed" in out
    assert "FAILED" in out


@pytest.mark.skipif(not SPIDER_DEV.is_file(), reason="Spider data not downloaded")
def test_every_spider_dev_query_links_at_least_one_table():
    schemas = load_schemas(SPIDER_TABLES)
    examples = json.loads(SPIDER_DEV.read_text(encoding="utf-8"))
    for example in examples:
        links = extract_links(example["query"], schemas[example["db_id"]])
        assert links.tables, example["query"]
