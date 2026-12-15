"""Tests for the scoring, join, comparison and backtick parts of approach2_t5/error_analysis.py.

They need no dataset: a tiny SQLite database in tmp_path stands in for the real ones.
"""

from __future__ import annotations

import sqlite3

import pytest

from approach2_t5 import error_analysis as ea
from common.schema import parse_schema

SCHEMA = parse_schema({
    "db_id": "schools",
    "table_names_original": ["frpm", "school list"],
    "column_names_original": [
        [-1, "*"], [0, "CDSCode"], [0, "Free Meal Count (K-12)"], [0, "Enrollment (K-12)"],
        [0, "Count"], [1, "CDSCode"], [1, "County"],
    ],
    "column_types": ["text", "text", "number", "number", "number", "text", "text"],
    "primary_keys": [1],
    "foreign_keys": [[5, 1]],
})


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "schools.sqlite"
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE frpm (CDSCode TEXT, "Free Meal Count (K-12)" REAL, '
                '"Enrollment (K-12)" REAL, Count INTEGER)')
    con.execute('CREATE TABLE "school list" (CDSCode TEXT, County TEXT)')
    con.executemany("INSERT INTO frpm VALUES (?, ?, ?, ?)", [("a", 5, 10, 1), ("b", 9, 10, 2)])
    con.executemany('INSERT INTO "school list" VALUES (?, ?)', [("a", "Alameda"), ("b", "Fresno")])
    con.commit()
    con.close()
    monkeypatch.setattr(ea.paths, "db_path", lambda dataset, db_id, split: str(path))
    return str(path)


def row(id_, pred, gold, **extra):
    return {"id": id_, "db_id": "schools", "question": "q", "pred_sql": pred, "gold_sql": gold, **extra}


# ---------------------------------------------------------------------------
# joins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sql, bucket", [
    ("SELECT a FROM t", "0 joins"),
    ("SELECT a FROM t WHERE b = 'x join y'", "0 joins"),
    ("SELECT a FROM t AS T1 JOIN u AS T2 ON T1.id = T2.id", "1 join"),
    ("SELECT a FROM t INNER JOIN u ON t.id = u.id", "1 join"),
    ("SELECT a FROM t JOIN u ON x JOIN v ON y", "2+ joins"),
    ("SELECT a FROM t join u ON x WHERE b IN (SELECT c FROM v JOIN w ON z)", "2+ joins"),
])
def test_join_bucket(sql, bucket):
    assert ea.join_bucket(sql) == bucket


# ---------------------------------------------------------------------------
# names that need backticks
# ---------------------------------------------------------------------------


def test_names_needing_quotes():
    assert ea.names_needing_quotes(SCHEMA) == ["Free Meal Count (K-12)", "Enrollment (K-12)", "school list"]


def test_unquoted_names_ignores_quoted_names_and_literals():
    names = ea.names_needing_quotes(SCHEMA)
    sql = ("SELECT T2.Free Meal Count (K-12) / `Enrollment (K-12)` FROM frpm AS T2 "
           "WHERE T2.CDSCode = 'Free Meal Count (K-12)' AND \"Enrollment (K-12)\" > 0")
    assert ea.unquoted_names(sql, names) == ["Free Meal Count (K-12)"]
    assert ea.unquoted_names("SELECT `Free Meal Count (K-12)` FROM frpm", names) == []
    assert ea.unquoted_names("SELECT Count FROM frpm", names) == []  # plain names are fine
    assert ea.unquoted_names("SELECT x FROM t", []) == []


def test_unquoted_names_case_insensitive_and_longest_match():
    names = ["Count (K-12)", "Free Meal Count (K-12)"]
    assert ea.unquoted_names("SELECT free meal count (k-12) FROM frpm", names) == ["free meal count (k-12)"]


def test_quote_names_makes_the_query_run(db):
    names = ea.names_needing_quotes(SCHEMA)
    pred = ("SELECT T2.Free Meal Count (K-12) / T2.Enrollment (K-12) FROM school list AS T1 "
            "JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode WHERE T1.County = 'Alameda'")
    fixed = ea.quote_names(pred, names)
    assert fixed == ("SELECT T2.`Free Meal Count (K-12)` / T2.`Enrollment (K-12)` FROM `school list` AS T1 "
                     "JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode WHERE T1.County = 'Alameda'")
    assert ea.quote_names(fixed, names) == fixed  # already quoted: unchanged
    con = sqlite3.connect(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute(pred)
    assert con.execute(fixed).fetchall() == [(0.5,)]


def test_unquoted_name_analysis(db):
    gold = "SELECT `Free Meal Count (K-12)` / `Enrollment (K-12)` FROM frpm WHERE CDSCode = 'a'"
    rows = [
        row("1", "SELECT Free Meal Count (K-12) / Enrollment (K-12) FROM frpm WHERE CDSCode = 'a'", gold),
        row("2", "SELECT Free Meal Count (K-12) FROM frpm", gold),
        row("3", gold, gold),
        row("4", "SELECT nope FROM frpm", gold),
    ]
    ea.execute_all(rows, "bird", "dev")
    result = ea.unquoted_name_analysis(rows, {"schools": SCHEMA}, "bird", "dev")
    assert result["predictions with unquoted names"] == 2
    assert result["of which failed to execute"] == 2
    assert result["share of all execution failures %"] == pytest.approx(100 * 2 / 3)
    assert result["failed, by error type"] == {"syntax error": 2}
    assert result["run after adding backticks"] == 2
    assert result["correct after adding backticks"] == 1
    assert result["EX gain from adding backticks (points)"] == pytest.approx(25.0)
    assert result["most common names"]["Free Meal Count (K-12)"] == 2
    assert rows[0]["unquoted_names"] == ["Free Meal Count (K-12)", "Enrollment (K-12)"]
    assert "unquoted_names" not in rows[2]


# ---------------------------------------------------------------------------
# scoring, tables, comparison
# ---------------------------------------------------------------------------


GOLD = "SELECT CDSCode FROM frpm WHERE Count = 1"


@pytest.fixture
def scored(db):
    rows = [
        row("1", GOLD, GOLD, difficulty="simple"),                                     # correct
        row("2", "SELECT CDSCode FROM frpm", GOLD, difficulty="simple"),               # wrong result
        row("3", "SELECT nope FROM frpm", GOLD, difficulty="moderate"),                # no such column
        row("4", "SELECT FROM frpm WHERE", GOLD, difficulty="challenging"),            # syntax error
        row("5", "", GOLD, difficulty="challenging"),                                  # empty -> fails
    ]
    ea.execute_all(rows, "bird", "dev")
    return rows


def test_execute_all_outcomes(scored):
    assert [r["outcome"] for r in scored] == [
        "correct", "wrong result", "execution error", "execution error", "execution error"]
    assert [r["error_type"] for r in scored] == [None, None, "no such column", "syntax error", "syntax error"]
    assert [r["correct"] for r in scored] == [True, False, False, False, False]


def test_execute_all_matches_eval_with_workers(scored):
    rows = [{k: v for k, v in r.items() if k in ("id", "db_id", "question", "pred_sql", "gold_sql")}
            for r in scored]
    ea.execute_all(rows, "bird", "dev", workers=2)
    assert [r["outcome"] for r in rows] == [r["outcome"] for r in scored]


def test_outcome_counts(scored):
    counts = ea.outcome_counts(scored)
    assert counts["n"] == 5
    assert counts["execution_accuracy"] == pytest.approx(20.0)
    assert counts["execution_success_rate"] == pytest.approx(40.0)
    assert (counts["correct"], counts["wrong result"], counts["execution error"]) == (1, 1, 3)
    assert counts["execution errors by type"] == {"syntax error": 2, "no such column": 1}


def test_ex_table_order_and_rates(scored):
    table = ea.ex_table(scored, lambda r: r["difficulty"], ["simple", "moderate", "challenging"])
    assert [t["group"] for t in table] == ["simple", "moderate", "challenging"]
    simple = table[0]
    assert (simple["n"], simple["correct"]) == (2, 1)
    assert simple["execution_accuracy"] == pytest.approx(50.0)
    assert simple["execution_success_rate"] == pytest.approx(100.0)
    assert table[2]["execution_success_rate"] == 0


def test_ex_table_unlisted_groups_go_last():
    rows = [{"correct": True, "error": None, "g": g} for g in ("b", "zz", "a")]
    assert [t["group"] for t in ea.ex_table(rows, lambda r: r["g"], ["b"])] == ["b", "a", "zz"]


def test_compare_runs():
    def r(id_, correct, error=None):
        return {"id": id_, "correct": correct, "error": error}

    this = [r("1", True), r("2", True), r("3", False, "err"), r("4", False), r("5", False)]
    base = [r("1", True), r("2", False, "err"), r("3", True), r("4", False, "err")]
    assert ea.compare_runs(this, base) == {
        "questions": 4,
        "both correct": 1,
        "only this run correct": 1,
        "only baseline correct": 1,
        "both wrong": 1,
        "error fixed (baseline failed to execute, this run ran)": 2,
        "error introduced (baseline ran, this run failed to execute)": 1,
    }


def test_print_helpers_run(scored, capsys):
    counts = ea.outcome_counts(scored)
    ea.print_outcomes({"A": counts, "B": counts})
    table = ea.ex_table(scored, lambda r: ea.join_bucket(r["gold_sql"]), ea.JOIN_BUCKETS)
    ea.print_ex_table("EX by joins", {"A": table, "B": table})
    out = capsys.readouterr().out
    assert "wrong result" in out and "0 joins" in out and "A EX" in out
