"""Tests for approach2_t5/self_correction.py and approach2_t5/eval_inference.py.

No model is loaded: a fake model returns fixed beam candidates, and a tiny SQLite
database plus tables.json in tmp_path stand in for the dataset.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from approach2_t5 import eval_inference
from approach2_t5.self_correction import (
    fallback,
    first_that_runs,
    query_tables,
    repair_sql,
    run_error,
    self_correct,
)
from common import paths
from common.io_utils import read_jsonl
from common.schema import parse_schema

TABLES = [{
    "db_id": "school",
    "table_names_original": ["schools", "frpm"],
    "column_names_original": [
        [-1, "*"], [0, "CDSCode"], [0, "County"], [0, "Phone"],
        [1, "CDSCode"], [1, "County Name"], [1, "Enrollment (K-12)"], [1, "PetType"],
    ],
    "column_types": ["text"] * 8,
    "primary_keys": [1],
    "foreign_keys": [[4, 1]],
}]
SCHEMA = parse_schema(TABLES[0])


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "school.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE schools (CDSCode TEXT, County TEXT, Phone TEXT)")
    con.execute('CREATE TABLE frpm (CDSCode TEXT, "County Name" TEXT, "Enrollment (K-12)" REAL, PetType TEXT)')
    con.executemany("INSERT INTO schools VALUES (?, ?, ?)", [("a", "Alameda", "111"), ("b", "Fresno", "222")])
    con.executemany("INSERT INTO frpm VALUES (?, ?, ?, ?)", [("a", "Alameda", 600, "dog"), ("b", "Fresno", 10, "cat")])
    con.commit()
    con.close()
    return str(path)


# ---------------------------------------------------------------------------
# running candidates
# ---------------------------------------------------------------------------


def test_run_error(db):
    assert run_error(db, "SELECT Phone FROM schools;") is None
    assert run_error(db, "") == "empty query"
    assert run_error(db, "   ") == "empty query"
    assert run_error(db, "SELECT nope FROM schools").startswith("no such column")


def test_fallback_skips_empty_and_failing(db):
    cands = ["SELECT nope FROM schools", "", "SELECT Phone FROM schools", "SELECT County FROM schools"]
    sql, source, attempts = fallback(cands, db)
    assert (sql, source) == ("SELECT Phone FROM schools", "beam 2")
    assert [a["error"] is None for a in attempts] == [False, False, True]


def test_fallback_keeps_first_when_none_runs(db):
    sql, source, _ = fallback(["SELECT nope FROM schools", ""], db)
    assert (sql, source) == ("SELECT nope FROM schools", "none ran")
    assert fallback([], db)[:2] == ("", "none ran")
    assert first_that_runs([], db) == (None, [])


# ---------------------------------------------------------------------------
# repairs
# ---------------------------------------------------------------------------


def test_query_tables():
    refs = query_tables("SELECT * FROM schools AS T1 JOIN frpm T2 ON T1.CDSCode = T2.CDSCode WHERE x", SCHEMA)
    assert refs == {"schools": ("schools", "schools"), "t1": ("schools", "T1"),
                    "frpm": ("frpm", "frpm"), "t2": ("frpm", "T2")}
    assert query_tables("SELECT * FROM schools WHERE County = 'x'", SCHEMA) == {"schools": ("schools", "schools")}
    assert query_tables("SELECT * FROM nope AS T1", SCHEMA) == {}


def test_repair_quotes_names(db):
    sql = "SELECT CDSCode FROM frpm WHERE Enrollment (K-12) > 500"
    fixed = repair_sql(sql, run_error(db, sql), SCHEMA)
    assert fixed == "SELECT CDSCode FROM frpm WHERE `Enrollment (K-12)` > 500"
    assert run_error(db, fixed) is None


def test_repair_switches_alias_to_the_table_with_the_column(db):
    sql = ("SELECT T1.Phone FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode "
           "WHERE T2.County = 'Alameda'")
    error = run_error(db, sql)
    assert error == "no such column: T2.County"
    fixed = repair_sql(sql, error, SCHEMA)
    assert fixed.endswith("WHERE T1.County = 'Alameda'")
    assert run_error(db, fixed) is None


def test_repair_does_not_make_a_join_compare_a_column_with_itself(db):
    sql = "SELECT T1.Phone FROM schools AS T1 JOIN frpm AS T2 ON T1.Phone = T2.Phone"
    assert repair_sql(sql, run_error(db, sql), SCHEMA) is None


def test_repair_near_miss_column(db):
    sql = "SELECT T2.pet_type FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode"
    fixed = repair_sql(sql, run_error(db, sql), SCHEMA)
    assert fixed == "SELECT T2.PetType FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode"
    unqualified = "SELECT pet_type FROM frpm WHERE CDSCode = 'pet_type'"
    assert repair_sql(unqualified, run_error(db, unqualified), SCHEMA) == \
        "SELECT PetType FROM frpm WHERE CDSCode = 'pet_type'"  # the literal is left alone


def test_repair_near_miss_table(db):
    sql = "SELECT Phone FROM school WHERE County = 'school'"
    fixed = repair_sql(sql, run_error(db, sql), SCHEMA)
    assert fixed == "SELECT Phone FROM schools WHERE County = 'school'"


def test_repair_gives_up(db):
    sql = "SELECT zzz FROM schools"
    assert repair_sql(sql, run_error(db, sql), SCHEMA) is None
    assert repair_sql("SELECT FROM", "near \"FROM\": syntax error", SCHEMA) is None


def test_self_correct_prefers_a_candidate_that_runs_over_a_repair(db):
    cands = ["SELECT pet_type FROM frpm", "SELECT PetType FROM frpm WHERE CDSCode = 'a'"]
    sql, source, _ = self_correct(cands, db, SCHEMA)
    assert (sql, source) == (cands[1], "beam 1")


def test_self_correct_repairs_over_several_rounds(db):
    # Two errors: the unquoted name, then the wrong alias.
    cands = ["", "SELECT T2.County FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode "
                 "WHERE T2.Enrollment (K-12) > 500"]
    sql, source, attempts = self_correct(cands, db, SCHEMA)
    assert source == "beam 1 repaired"
    assert sql == ("SELECT T1.County FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode "
                   "WHERE T2.`Enrollment (K-12)` > 500")
    assert [a.get("round") for a in attempts[2:]] == [1, 2]
    assert run_error(db, sql) is None


def test_self_correct_keeps_first_when_nothing_helps(db):
    sql, source, _ = self_correct(["SELECT zzz FROM schools", "SELECT FROM"], db, SCHEMA)
    assert (sql, source) == ("SELECT zzz FROM schools", "none ran")


# ---------------------------------------------------------------------------
# eval_inference
# ---------------------------------------------------------------------------

QUESTIONS = [
    {"id": "q0", "db_id": "school", "question": "phones?", "gold_sql": "SELECT Phone FROM schools"},
    {"id": "q1", "db_id": "school", "question": "pets?", "gold_sql": "SELECT PetType FROM frpm"},
    {"id": "q2", "db_id": "school", "question": "counties?", "gold_sql": "SELECT County FROM schools"},
]
CANDIDATES = {
    "phones?": ["SELECT Phone FROM schools", "SELECT County FROM schools"],
    "pets?": ["", "SELECT pet_type FROM frpm"],      # nothing runs; the repair of beam 1 does
    "counties?": ["SELECT nope FROM schools", "SELECT County FROM schools"],
}


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict_batch(self, rows, num_candidates=1):
        self.calls.append((len(rows), num_candidates))
        return [CANDIDATES[r["question"]][:num_candidates] for r in rows]


@pytest.fixture
def fake_data(tmp_path, db, monkeypatch):
    (tmp_path / "tables.json").write_text(json.dumps(TABLES), encoding="utf-8")
    for name in ("spider_dev", "bird_dev"):  # bird_dev: eval.evaluate without the official Spider script
        with open(tmp_path / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for q in QUESTIONS:
                f.write(json.dumps(q) + "\n")
    monkeypatch.setattr(paths, "tables_json", lambda dataset, split: str(tmp_path / "tables.json"))
    monkeypatch.setattr(paths, "jsonl_path", lambda dataset, split: str(tmp_path / f"{dataset}_{split}.jsonl"))
    monkeypatch.setattr(paths, "db_path", lambda dataset, db_id, split: db)
    monkeypatch.setattr(paths, "REPO_DIR", str(tmp_path))
    return tmp_path


CONFIG = {"experiment_name": "t5_spiderbird_retrieval"}


def test_predictions_path(fake_data):
    path = eval_inference.predictions_path(CONFIG, "bird", "dev", "spiderbird_retrieval_fallback")
    assert path.replace("\\", "/").endswith(
        "outputs/t5_spiderbird_retrieval/predictions/bird_dev_spiderbird_retrieval_fallback.jsonl")
    limited = eval_inference.predictions_path(CONFIG, "bird", "dev", "spiderbird_retrieval_fallback", 10)
    assert limited.endswith("bird_dev_spiderbird_retrieval_fallback_limit10.jsonl")


def test_run_all_settings_from_one_beam_search(fake_data):
    model = FakeModel()
    written = eval_inference.run(model, CONFIG, "spider", "dev", eval_inference.SETTINGS, num_candidates=2)
    assert model.calls == [(3, 2)]

    def preds(setting):
        return {r["id"]: (r["pred_sql"], r["source"]) for r in read_jsonl(written[setting])}

    assert preds("spiderbird_retrieval_selfcorrect_off") == {
        "q0": ("SELECT Phone FROM schools", "beam 0"),
        "q1": ("", "beam 0"),
        "q2": ("SELECT nope FROM schools", "beam 0"),
    }
    assert preds("spiderbird_retrieval_fallback") == {
        "q0": ("SELECT Phone FROM schools", "beam 0"),
        "q1": ("", "none ran"),
        "q2": ("SELECT County FROM schools", "beam 1"),
    }
    assert preds("spiderbird_retrieval_selfcorrect_on") == {
        "q0": ("SELECT Phone FROM schools", "beam 0"),
        "q1": ("SELECT PetType FROM frpm", "beam 1 repaired"),
        "q2": ("SELECT County FROM schools", "beam 1"),
    }


def test_written_file_is_scored_by_eval(fake_data):
    from eval.evaluate import evaluate

    written = eval_inference.run(FakeModel(), CONFIG, "spider", "dev",
                                 ["spiderbird_retrieval_selfcorrect_on"], num_candidates=2)
    metrics, per_question = evaluate(written["spiderbird_retrieval_selfcorrect_on"], "bird", "dev",
                                     save=False, workers=1)
    assert metrics["execution_accuracy"] == pytest.approx(100.0)
    assert [q["id"] for q in per_question] == ["q0", "q1", "q2"]


def test_run_limit(fake_data):
    model = FakeModel()
    written = eval_inference.run(model, CONFIG, "spider", "dev", ["spiderbird_retrieval_fallback"], limit=2)
    assert model.calls == [(2, 4)]
    assert written["spiderbird_retrieval_fallback"].endswith("_limit2.jsonl")
    assert len(read_jsonl(written["spiderbird_retrieval_fallback"])) == 2


def test_choose_rejects_unknown_setting(db):
    with pytest.raises(ValueError):
        eval_inference.choose("nope", ["SELECT 1"], db, SCHEMA)


def test_parse_args():
    args = eval_inference.parse_args([
        "--config", "c.yaml", "--checkpoint", "ck", "--dataset", "bird", "--setting", "all",
        "--device", "cpu", "--limit", "10"])
    assert (args.dataset, args.split, args.setting, args.device, args.limit, args.num_candidates) == \
        ("bird", "dev", "all", "cpu", 10, 4)
    with pytest.raises(SystemExit):
        eval_inference.parse_args(["--config", "c", "--checkpoint", "k", "--setting", "bogus"])
