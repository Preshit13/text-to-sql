"""Tests for eval/sql_exec.py and eval/evaluate.py. They build a tiny database, so no dataset is needed.
Run from the repo root: python -m pytest"""
import sqlite3

import pytest

from common.io_utils import read_jsonl, write_jsonl
from eval.evaluate import clean_sql, score_one
from eval.sql_exec import execute_sql, same_result


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "shop.sqlite")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        INSERT INTO customer VALUES (1, 'Ann', 'Boston'), (2, 'Bob', 'Boston'), (3, 'Cy', 'Salem');
    """)
    conn.commit()
    conn.close()
    return path


def test_good_query(db):
    rows, err = execute_sql(db, "SELECT count(*) FROM customer")
    assert err is None and rows == [(3,)]


def test_bad_query_gives_error_not_exception(db):
    rows, err = execute_sql(db, "SELECT salary FROM customer")
    assert rows is None and "no such column" in err


def test_timeout(db):
    slow = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
    rows, err = execute_sql(db, slow, timeout=0.3)
    assert rows is None and "timeout" in err


def test_database_is_read_only(db):
    _, err = execute_sql(db, "DELETE FROM customer")
    assert err is not None
    assert execute_sql(db, "SELECT count(*) FROM customer")[0] == [(3,)]


def test_same_result_ignores_row_order():
    assert same_result([(1,), (2,)], [(2,), (1,)])
    assert not same_result([(1,)], [(2,)])


def test_score_one(db):
    gold = "SELECT name FROM customer WHERE city = 'Boston'"
    assert score_one((db, "SELECT name FROM customer WHERE id < 3", gold))["correct"]
    wrong = score_one((db, "SELECT name FROM customer", gold))
    assert wrong["ran"] and not wrong["correct"]
    assert not score_one((db, "SELEC name", gold))["ran"]


def test_clean_sql():
    assert clean_sql("SELECT 1 ;\n") == "SELECT 1"
    assert clean_sql("") == "SELECT"      # an empty prediction becomes a query that fails


def test_jsonl_round_trip(tmp_path):
    path = str(tmp_path / "x.jsonl")
    rows = [{"id": "a", "pred_sql": "SELECT 1"}, {"id": "b", "pred_sql": "SELECT 'é'"}]
    write_jsonl(path, rows)
    assert read_jsonl(path) == rows
