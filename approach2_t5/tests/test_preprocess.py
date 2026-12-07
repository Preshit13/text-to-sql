"""Tests for approach2_t5/preprocess.py. They need no dataset and no network.

The common.paths functions are pointed at a tiny fake data folder in tmp_path.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

import common.schema
from approach2_t5 import preprocess
from approach2_t5.preprocess import (
    SchemaOptions,
    build_examples,
    format_input,
    length_stats,
    normalize_sql,
    token_lengths,
)
from common import paths
from common.schema import parse_schema, serialize_schema

TABLES = [
    {
        "db_id": "shop",
        "table_names_original": ["Product", "Sale"],
        "column_names_original": [
            [-1, "*"], [0, "Product_ID"], [0, "Name"], [1, "Sale_ID"], [1, "Product_ID"],
        ],
        "column_types": ["text", "number", "text", "number", "number"],
        "primary_keys": [1, 3],
        "foreign_keys": [[4, 1]],
    },
    {
        "db_id": "school",
        "table_names_original": ["Student"],
        "column_names_original": [[-1, "*"], [0, "Student_ID"], [0, "City"]],
        "column_types": ["text", "number", "text"],
        "primary_keys": [1],
        "foreign_keys": [],
    },
]

SPIDER_ROWS = [
    {"id": "spider_dev_0", "dataset": "spider", "db_id": "shop",
     "question": "How many  products are there ?", "evidence": None,
     "gold_sql": "SELECT count(*)  FROM  Product", "split": "dev"},
    {"id": "spider_dev_1", "dataset": "spider", "db_id": "school",
     "question": "List the cities.", "evidence": None,
     "gold_sql": "SELECT City FROM Student", "split": "dev"},
    {"id": "spider_dev_2", "dataset": "spider", "db_id": "shop",
     "question": "Names of products?", "evidence": None,
     "gold_sql": "SELECT Name\nFROM Product", "split": "dev"},
]

BIRD_ROWS = [
    {"id": "bird_dev_0", "dataset": "bird", "db_id": "shop",
     "question": "Which product sold most?", "evidence": "most refers to  MAX(count)",
     "gold_sql": "SELECT Name FROM Product", "split": "dev"},
    {"id": "bird_dev_1", "dataset": "bird", "db_id": "shop",
     "question": "How many sales?", "evidence": "",
     "gold_sql": "SELECT count(*) FROM Sale", "split": "dev"},
    {"id": "bird_dev_2", "dataset": "bird", "db_id": "school",
     "question": "How many students?", "evidence": None,
     "gold_sql": "SELECT count(*) FROM Student", "split": "dev"},
]


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """Write the fake tables.json, JSONL rows, and SQLite databases, and point common.paths at them."""
    tables_path = tmp_path / "tables.json"
    tables_path.write_text(json.dumps(TABLES), encoding="utf-8")

    for name, rows in (("spider_dev", SPIDER_ROWS), ("bird_dev", BIRD_ROWS)):
        with open(tmp_path / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    conn = sqlite3.connect(tmp_path / "shop.sqlite")
    conn.execute("CREATE TABLE Product (Product_ID INTEGER, Name TEXT)")
    conn.execute("INSERT INTO Product VALUES (1, 'Lamp'), (2, 'Desk')")
    conn.execute("CREATE TABLE Sale (Sale_ID INTEGER, Product_ID INTEGER)")
    conn.execute("INSERT INTO Sale VALUES (10, 1)")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(tmp_path / "school.sqlite")
    conn.execute("CREATE TABLE Student (Student_ID INTEGER, City TEXT)")
    conn.execute("INSERT INTO Student VALUES (7, 'Boston')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(paths, "tables_json", lambda dataset, split: str(tables_path))
    monkeypatch.setattr(
        paths, "jsonl_path", lambda dataset, split: str(tmp_path / f"{dataset}_{split}.jsonl")
    )
    monkeypatch.setattr(
        paths, "db_path", lambda dataset, db_id, split: str(tmp_path / f"{db_id}.sqlite")
    )
    return tmp_path


def config_with(**schema_options):
    return {"experiment_name": "test", "dataset": "spider", "schema": schema_options}


def schema_text(db_id, **options):
    entry = next(t for t in TABLES if t["db_id"] == db_id)
    return serialize_schema(parse_schema(entry), **options)


# --- input format ----------------------------------------------------------


def test_spider_input_format(fake_data):
    examples = build_examples("spider", "dev", config_with())

    assert [e["id"] for e in examples] == ["spider_dev_0", "spider_dev_1", "spider_dev_2"]
    assert examples[0] == {
        "id": "spider_dev_0",
        "db_id": "shop",
        "input_text": "How many products are there ? | shop | "
        "Product: Product_ID, Name | Sale: Sale_ID, Product_ID",
        "target_text": "SELECT count(*) FROM Product",
    }
    assert examples[1]["input_text"] == "List the cities. | school | Student: Student_ID, City"


def test_bird_input_with_evidence(fake_data):
    example = build_examples("bird", "dev", config_with())[0]
    # Evidence comes right after the question, before db_id and schema, so
    # truncation from the end can only cut schema text.
    assert example["input_text"] == (
        "Which product sold most? | evidence: most refers to MAX(count) | shop"
        " | Product: Product_ID, Name | Sale: Sale_ID, Product_ID"
    )


@pytest.mark.parametrize("index", [1, 2])  # evidence "" and evidence None
def test_bird_input_without_evidence(fake_data, index):
    example = build_examples("bird", "dev", config_with())[index]
    assert "evidence" not in example["input_text"]
    db_id = BIRD_ROWS[index]["db_id"]
    assert example["input_text"].startswith(f"{BIRD_ROWS[index]['question']} | {db_id} | ")


def test_format_input_order():
    assert format_input("q", "db", "t: a") == "q | db | t: a"
    assert format_input("q", "db", "t: a | u: b", evidence="e") == "q | evidence: e | db | t: a | u: b"


def test_format_input_ignores_whitespace_only_evidence():
    assert format_input("q", "db", "t: a", evidence="   ") == "q | db | t: a"


# --- schema options --------------------------------------------------------


def test_schema_options_are_passed_through(fake_data):
    options = {"include_types": True, "include_keys": True, "lowercase": True}
    example = build_examples("spider", "dev", config_with(**options))[0]

    expected_schema = schema_text("shop", **options)
    assert example["input_text"] == f"How many products are there ? | shop | {expected_schema}"
    # Spot-check that each option did something.
    assert "product_id (number, primary key)" in expected_schema
    assert "foreign keys: sale.product_id = product.product_id" in expected_schema


def test_sample_values_come_from_the_database(fake_data):
    example = build_examples("spider", "dev", config_with(sample_values=2))[0]
    assert "Name [Lamp, Desk]" in example["input_text"]


def test_missing_schema_section_uses_defaults():
    assert SchemaOptions.from_config({}) == SchemaOptions()


def test_unknown_db_id_raises(fake_data):
    rows = [dict(SPIDER_ROWS[0], db_id="nope")]
    with open(fake_data / "spider_dev.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(KeyError, match="nope"):
        build_examples("spider", "dev", config_with())


# --- target normalization --------------------------------------------------


def test_target_whitespace_is_normalized(fake_data):
    examples = build_examples("spider", "dev", config_with())
    assert examples[0]["target_text"] == "SELECT count(*) FROM Product"
    assert examples[2]["target_text"] == "SELECT Name FROM Product"


def test_normalize_sql_keeps_whitespace_inside_quotes():
    sql = "SELECT  a ,\n b FROM t WHERE x  =  'Gottlieb ,  Becker' AND y = \"a  b\" AND `my  col` > 1 "
    assert normalize_sql(sql) == (
        "SELECT a , b FROM t WHERE x = 'Gottlieb ,  Becker' AND y = \"a  b\" AND `my  col` > 1"
    )


def test_normalize_sql_handles_escaped_quotes():
    assert normalize_sql("SELECT  'it''s  here'  FROM  t") == "SELECT 'it''s  here' FROM t"


# --- caching ---------------------------------------------------------------


def test_tables_json_is_loaded_once(fake_data, monkeypatch):
    calls = []
    real_load = preprocess.load_schemas
    monkeypatch.setattr(preprocess, "load_schemas", lambda p: calls.append(p) or real_load(p))

    build_examples("spider", "dev", config_with())
    assert len(calls) == 1


def test_each_database_is_read_once(fake_data, monkeypatch):
    opened = []
    real_open = common.schema._open_read_only
    monkeypatch.setattr(
        common.schema, "_open_read_only", lambda p: opened.append(str(p)) or real_open(p)
    )

    examples = build_examples("spider", "dev", config_with(sample_values=1))

    # 3 questions on 2 databases: each database is opened exactly once.
    assert len(examples) == 3
    assert sorted(opened) == sorted([str(fake_data / "shop.sqlite"), str(fake_data / "school.sqlite")])
    # Questions on the same database get the same schema text.
    assert examples[0]["input_text"].split(" | ", 2)[2] == examples[2]["input_text"].split(" | ", 2)[2]


def test_no_database_access_without_sample_values(fake_data, monkeypatch):
    opened = []
    monkeypatch.setattr(common.schema, "_open_read_only", lambda p: opened.append(p))
    build_examples("spider", "dev", config_with(sample_values=0))
    assert opened == []


# --- length statistics -----------------------------------------------------


class FakeTokenizer:
    """Splits on spaces and adds one end-of-sequence token, like T5's </s>."""

    def __call__(self, texts, add_special_tokens=True, truncation=False):
        return {"input_ids": [t.split() + (["</s>"] if add_special_tokens else []) for t in texts]}


def test_token_lengths_and_stats():
    lengths = token_lengths(FakeTokenizer(), ["a", "a b", "a b c", "a b c d"])
    assert lengths == [2, 3, 4, 5]

    stats = length_stats(lengths, max_length=3)
    assert stats["min"] == 2 and stats["max"] == 5
    assert stats["median"] == 3.5
    assert stats["p95"] == pytest.approx(4.85)
    assert stats["pct_over"] == 50.0


def test_default_output_path_is_under_outputs():
    path = preprocess.default_output_path({"experiment_name": "exp"}, "spider", "dev")
    assert path.replace("\\", "/").endswith("outputs/exp/preprocessed/spider_dev.jsonl")
