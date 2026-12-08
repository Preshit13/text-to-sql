"""Tests for the approach 3 pipeline pieces that need no model: classifier inputs and
labels, the pruning rule, and voting. Run from the repo root: python -m pytest"""

from __future__ import annotations

import random

import pytest

from approach3_linking.classifier import gold_keys, query_text, schema_items, training_pairs
from approach3_linking.prune import linking_quality, pick
from approach3_linking.views import first_that_runs, vote
from common.schema import parse_schema

# singer and concert are joined through the bridge table singer_in_concert.
ENTRY = {
    "db_id": "concerts",
    "table_names_original": ["Singer", "Concert", "Singer_In_Concert", "Stadium"],
    "column_names_original": [
        [-1, "*"],
        [0, "Singer_ID"], [0, "Name"], [0, "Age"],
        [1, "Concert_ID"], [1, "Stadium_ID"], [1, "Year"],
        [2, "Concert_ID"], [2, "Singer_ID"],
        [3, "Stadium_ID"], [3, "Capacity"],
    ],
    "column_types": ["text", "number", "text", "number", "number", "number", "text",
                     "number", "number", "number", "number"],
    "primary_keys": [1, 4, [7, 8], 9],
    "foreign_keys": [[5, 9], [7, 4], [8, 1]],
}


@pytest.fixture
def schema():
    return parse_schema(ENTRY)


# ---- classifier inputs


def test_query_text_adds_evidence_as_hint():
    assert query_text("How many?") == "How many?"
    assert query_text("How many?", "count rows") == "How many? Hint: count rows"


def test_schema_items_lists_tables_then_columns(schema):
    items = schema_items(schema)
    keys = [k for k, _ in items]
    assert keys[:4] == ["singer", "concert", "singer_in_concert", "stadium"]
    assert len(items) == 4 + 10
    assert dict(items)["singer"] == "table Singer with columns Singer_ID, Name, Age"
    assert dict(items)["singer.age"] == "column Age of table Singer, type number"


def test_gold_keys(schema):
    assert gold_keys("SELECT name FROM singer WHERE age > 30", schema) == {"singer", "singer.name", "singer.age"}


def test_training_pairs_keep_all_tables_and_used_columns(schema):
    rows = [{"db_id": "concerts", "question": "Names of old singers?",
             "gold_sql": "SELECT name FROM singer WHERE age > 30"}]
    pairs = training_pairs(rows, {"concerts": schema}, negatives=4, rng=random.Random(0))
    positives = sorted(text for _, text, y in pairs if y == 1)
    assert positives == ["column Age of table Singer, type number",
                         "column Name of table Singer, type text",
                         "table Singer with columns Singer_ID, Name, Age"]
    # 4 tables + 2 used columns + 1 hard negative (Singer_ID, the only unused column
    # of a used table; up to 2 allowed) + 2 easy negatives from other tables
    assert len(pairs) == 9
    assert ("Names of old singers?", "column Singer_ID of table Singer, type number", 0) in pairs


def test_training_pairs_skip_unparsable_sql(schema):
    rows = [{"db_id": "concerts", "question": "?", "gold_sql": "SELEC name FRM"}]
    assert training_pairs(rows, {"concerts": schema}, negatives=4, rng=random.Random(0)) == []


# ---- pruning


def test_pick_keeps_high_scores_and_keys(schema):
    scores = {"singer": 0.9, "singer.name": 0.8, "concert": 0.001, "stadium": 0.001}
    assert pick(scores, schema) == {"Singer": ["Singer_ID", "Name"]}


def test_pick_keeps_a_table_with_a_confident_column(schema):
    scores = {"singer": 0.9, "stadium": 0.0, "stadium.capacity": 0.7}
    kept = pick(scores, schema)
    assert set(kept) == {"Singer", "Stadium"}
    assert kept["Stadium"] == ["Stadium_ID", "Capacity"]


def test_pick_always_keeps_the_best_table(schema):
    assert set(pick({"concert": 0.001}, schema)) == {"Concert"}


def test_pick_adds_bridge_table_and_join_keys(schema):
    scores = {"singer": 0.9, "singer.name": 0.9, "concert": 0.9, "concert.year": 0.9}
    kept = pick(scores, schema)
    assert set(kept) == {"Singer", "Concert", "Singer_In_Concert"}
    assert kept["Singer_In_Concert"] == ["Concert_ID", "Singer_ID"]
    assert set(pick(scores, schema, bridge=False)) == {"Singer", "Concert"}


def test_cutoffs_control_what_is_kept(schema):
    scores = {"singer": 0.9, "singer.age": 0.05, "stadium": 0.05}
    assert pick(scores, schema, tau_t=0.02, tau_c=0.01) == {
        "Singer": ["Singer_ID", "Age"], "Stadium": ["Stadium_ID"]}
    assert pick(scores, schema, tau_t=0.5, tau_c=0.5) == {"Singer": ["Singer_ID"]}


def test_linking_quality(schema):
    rows = [{"id": "q1", "db_id": "concerts", "gold_sql": "SELECT name FROM singer WHERE age > 30"}]
    scores = {"q1": {"singer": 0.9, "singer.name": 0.9, "stadium": 0.9}}
    m = linking_quality(rows, {"concerts": schema}, scores, 0.5, 0.5)
    assert m["table_recall"] == 100 and m["table_precision"] == 50
    assert m["all_tables"] == 100 and m["all_columns"] == 0   # Age was pruned away
    assert m["column_recall"] == 50


# ---- voting


def test_vote_majority_wins():
    assert vote([[(1,)], [(2,)], [(2,)], [(3,)]]) == (1, 2)


def test_vote_tie_goes_to_first():
    assert vote([[(1,)], [(2,)]]) == (0, 1)


def test_vote_ignores_row_order_and_failed_queries():
    assert vote([None, [(1,), (2,)], [(2,), (1,)]]) == (1, 2)
    assert vote([None, None]) == (0, 0)


def test_first_that_runs():
    assert first_that_runs([None, [(1,)], [(2,)]]) == 1
    assert first_that_runs([None, None]) == 0
