"""Tests for approach 1 that need no GPU, no model download and no dataset."""
import collections
import sqlite3

import pytest

from approach1_qwen.build_dpo_pairs import label_question, make_pairs
from approach1_qwen.data import db_fold, token_batches
from approach1_qwen.model import QwenTextToSQL
from approach1_qwen.prompt import build_correction_prompt, build_messages, extract_sql
from approach1_qwen.schema import schema_from_sqlite, schema_text
from shared.self_correction import check, first_that_runs, self_correct

DB = {
    "db_id": "shop",
    "table_names_original": ["customer", "order item"],
    "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [1, "id"], [1, "customer_id"], [1, "price"]],
    "column_types": ["text", "number", "text", "number", "number", "number"],
    "primary_keys": [1, 3],
    "foreign_keys": [[4, 1]],
}


@pytest.fixture
def db_file(tmp_path):
    path = str(tmp_path / "shop.sqlite")
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), price REAL);
        INSERT INTO customer VALUES (1, 'Ann'), (2, 'Bo');
        INSERT INTO orders VALUES (1, 1, 5.0), (2, 1, 7.5);
    """)
    con.close()
    return path


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "\n".join(m["role"] + ": " + m["content"] for m in messages)


def test_schema_text_has_tables_keys_and_quotes():
    text = schema_text(DB)
    assert "CREATE TABLE customer" in text
    assert '"order item"' in text            # a name with a space is quoted
    assert "primary key" in text.lower()
    assert "customer_id" in text and "foreign keys" in text.lower()


def test_schema_from_sqlite_matches_the_file(db_file):
    text = schema_text(schema_from_sqlite(db_file))
    assert "CREATE TABLE customer" in text and "CREATE TABLE orders" in text
    assert "price" in text


def test_messages_put_hint_between_schema_and_question():
    user = build_messages("How many?", "CREATE TABLE t (a);", "a means apples")[1]["content"]
    assert user.index("CREATE TABLE") < user.index("Hint: a means apples") < user.index("Question: How many?")
    assert "Hint" not in build_messages("How many?", "CREATE TABLE t (a);")[1]["content"]


def test_correction_prompt_shows_failed_query_and_error():
    text = build_correction_prompt(FakeTok(), "q", "schema", None, "SELECT x", "Error: no such column: x")
    assert "assistant: SELECT x" in text and "no such column: x" in text


def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("<think>hmm</think>\nSELECT a\nFROM t; SELECT 2") == "SELECT a FROM t"


def test_db_fold_is_stable_and_uses_both_folds():
    assert db_fold("concert_singer") == db_fold("concert_singer")
    assert {db_fold("db%d" % i) for i in range(50)} == {0, 1}


def test_token_batches_respect_the_budget():
    lengths = [10, 200, 30, 190, 20, 15]
    batches = token_batches(lengths, 400, 64, False)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert max(lengths[i] for i in b) * len(b) <= 400


def test_label_question(db_file):
    gold = "SELECT name FROM customer WHERE id = 1"
    cands = ["SELECT name FROM customer WHERE id=1", "SELECT name FROM customer", "SELECT nme FROM customer"]
    _, labels = label_question(("q1", db_file, gold, cands))
    assert list(labels.values()) == ["correct", "wrong", "error"]
    assert label_question(("q1", db_file, "SELECT nope FROM customer", cands)) == ("q1", None)


def test_make_pairs_picks_most_sampled_correct_query():
    row = {"id": "q1"}
    counts = collections.Counter({"good_a": 3, "good_b": 1, "bad_rows": 2, "bad_err": 2})
    labels = {"good_a": "correct", "good_b": "correct", "bad_rows": "wrong", "bad_err": "error"}
    pairs = make_pairs([(row, counts, labels)])
    assert len(pairs) == 2 and {p["chosen"] for p in pairs} == {"good_a"}
    assert {p["neg_type"] for p in pairs} == {"wrong", "error"}
    only_err = make_pairs([(row, counts, labels)], neg_type="error")
    assert [p["rejected"] for p in only_err] == ["bad_err"]
    # nothing to contrast when every candidate is correct
    assert make_pairs([(row, collections.Counter({"good_a": 8}), labels)]) == []


def test_check_and_first_that_runs(db_file):
    assert check(db_file, "SELECT name FROM customer") is None
    assert "no such column" in check(db_file, "SELECT salary FROM customer")
    assert check(db_file, "SELECT name FROM customer WHERE id = 9", empty_is_failure=True) is not None
    sql, attempts = first_that_runs(["SELECT x FROM customer", "SELECT name FROM customer"], db_file)
    assert sql == "SELECT name FROM customer" and len(attempts) == 2


class RepairModel:
    """Fails first, gives a working query when asked to repair."""
    def __init__(self):
        self.errors = []

    def predict(self, question, db_id, evidence=None, num_candidates=1):
        return ["SELECT salary FROM customer"]

    def repair(self, question, db_id, failed_sql, error, evidence=None):
        self.errors.append(error)
        return "SELECT name FROM customer"


class CandidateModel:
    def predict(self, question, db_id, evidence=None, num_candidates=1):
        return ["SELECT salary FROM customer", "SELECT nme FROM customer", "SELECT name FROM customer"][:num_candidates]


def test_self_correct_reprompt(db_file):
    model = RepairModel()
    sql, attempts = self_correct(model, "names?", "shop", db_file)
    assert sql == "SELECT name FROM customer" and len(attempts) == 2
    assert "no such column" in model.errors[0]


def test_self_correct_fallback_and_giving_up(db_file):
    sql, attempts = self_correct(CandidateModel(), "names?", "shop", db_file)
    assert sql == "SELECT name FROM customer" and len(attempts) == 3
    # only two candidates and both fail: keep the first answer
    sql, _ = self_correct(CandidateModel(), "names?", "shop", db_file, num_candidates=2)
    assert sql == "SELECT salary FROM customer"


def test_model_class_predict_and_repair(monkeypatch):
    import approach1_qwen.model as m
    monkeypatch.setattr(m, "find_db", lambda db_id: DB)
    seen = []

    def fake_generate(model, tok, prompts, num_candidates=1, temperature=0.0, max_new_tokens=300):
        seen.append(prompts[0])
        return [["SELECT count(*) FROM customer"]]

    model = QwenTextToSQL({}, tokenizer=FakeTok(), model=object(), generate=fake_generate)
    assert model.predict("How many customers?", "shop") == ["SELECT count(*) FROM customer"]
    assert "CREATE TABLE customer" in seen[0] and "Question: How many customers?" in seen[0]
    assert model.repair("How many customers?", "shop", "SELECT x", "Error: no such column: x") == "SELECT count(*) FROM customer"
    assert "That query failed." in seen[1]
    with pytest.raises(ValueError):
        model.predict("q", "shop", num_candidates=0)
