"""Tests for the approach 3 generator inputs, model.py, and the configs. No model is downloaded:
model.py gets a stand-in scorer and generator. Run from the repo root: python -m pytest"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import yaml

from approach3_linking import model as model_module
from approach3_linking.classifier import config_defaults
from approach3_linking.generator import (
    build_messages,
    extract_sql,
    gold_subset,
    schema_text,
    tokenize_example,
    training_subset,
)
from approach3_linking.tests.test_pipeline import ENTRY
from common.schema import parse_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((REPO_ROOT / "configs").glob("linking_*.yaml"))
SQL = "SELECT name FROM singer WHERE age > 30"


@pytest.fixture
def schema():
    return parse_schema(ENTRY)


# ---- inputs


def test_gold_subset(schema):
    assert gold_subset(SQL, schema) == {"Singer": ["Name", "Age"]}


def test_training_subset_modes(schema):
    rng = random.Random(0)
    assert training_subset(SQL, schema, "full", rng) is None
    assert training_subset(SQL, schema, "gold", rng) == {"Singer": ["Name", "Age"]}
    with pytest.raises(ValueError):
        training_subset(SQL, schema, "everything", rng)


def test_noise_subset_keeps_gold_and_adds_extras(schema):
    for seed in range(20):
        subset = training_subset(SQL, schema, "noise", random.Random(seed))
        assert {"Name", "Age"} <= set(subset["Singer"])
        assert len(subset["Singer"]) == 3          # one extra column is all Singer has left
        assert len(subset) <= 3                    # at most 2 extra tables
        for table, columns in subset.items():      # columns stay in schema order
            order = [c.name for c in schema.table(table).columns]
            assert columns == sorted(columns, key=order.index)


def test_schema_text_uses_config_options(schema):
    text = schema_text(schema, {"Singer": ["Name"]}, {"include_types": True})
    assert text == "Singer: Name (text)"


def test_build_messages():
    messages = build_messages("How many?", "singer: name", "count them")
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Database schema:\nsinger: name\n\nQuestion: How many?\nHint: count them"
    assert "Hint" not in build_messages("How many?", "singer: name")[1]["content"]


@pytest.mark.parametrize("text, sql", [
    ("SELECT count(*) FROM singer", "SELECT count(*) FROM singer"),
    ("```sql\nSELECT name\nFROM singer;\n```", "SELECT name FROM singer"),
    ("SELECT 1; SELECT 2", "SELECT 1"),
    ("  SELECT  name   FROM singer  ", "SELECT name FROM singer"),
])
def test_extract_sql(text, sql):
    assert extract_sql(text) == sql


class CharTokenizer:
    """One token per character; enough to test where the loss mask goes."""

    eos_token = "$"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(m["content"] for m in messages) + ">"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_tokenize_example_masks_the_prompt():
    messages = [{"role": "user", "content": "q"}]
    ex = tokenize_example(CharTokenizer(), messages, "SQL", max_length=100)
    assert ex["input_ids"] == [ord(c) for c in "q>SQL$"]
    assert ex["labels"] == [-100, -100] + [ord(c) for c in "SQL$"]
    assert tokenize_example(CharTokenizer(), messages, "SQL", max_length=5) is None


# ---- model.py


class FakeGenerator:
    def __init__(self):
        self.messages = None

    def generate(self, messages_list, num_candidates=1):
        self.messages = messages_list[0]
        return [["SELECT 1", "SELECT 2"][:num_candidates]]


def make_model(monkeypatch, schema, mode="linked"):
    monkeypatch.setattr(model_module, "load_schemas", lambda path: {"concerts": schema})
    config = {"dataset": "spider", "pruning": {"tau_t": 0.5, "tau_c": 0.5},
              "schema": {"include_types": False}, "inference": {"schema": mode}}
    scores = {"singer": 0.9, "singer.name": 0.9}
    generator = FakeGenerator()
    model = model_module.LinkingTextToSQL(config, scorer=lambda q, e, s: scores, generator=generator)
    return model, generator


def test_model_prunes_then_generates(monkeypatch, schema):
    model, generator = make_model(monkeypatch, schema)
    assert model.predict("Names of singers?", "concerts", num_candidates=2) == ["SELECT 1", "SELECT 2"]
    assert "Database schema:\nSinger: Singer_ID, Name\n" in generator.messages[1]["content"]


def test_model_full_schema_skips_the_classifier(monkeypatch, schema):
    model, generator = make_model(monkeypatch, schema, mode="full")
    model.predict("Names of singers?", "concerts")
    assert "Stadium:" in generator.messages[1]["content"]


def test_model_rejects_bad_num_candidates(monkeypatch, schema):
    model, _ = make_model(monkeypatch, schema)
    with pytest.raises(ValueError):
        model.predict("?", "concerts", num_candidates=0)


# ---- configs


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_linking_configs(path):
    config = yaml.safe_load(path.read_text())
    assert config["approach"] == "linking" and config["seed"] == 42
    assert config["generator"]["train_schema"] in ("noise", "gold", "full")
    assert config["inference"]["schema"] in ("linked", "full")
    if config["inference"]["schema"] == "linked":
        assert {"tau_t", "tau_c"} <= config["pruning"].keys()
        assert "checkpoint" in config["classifier"]


def test_classifier_reads_its_config_section():
    config = yaml.safe_load((REPO_ROOT / "configs" / "linking_spiderbird_qwen05b.yaml").read_text())
    defaults = config_defaults(config)
    assert defaults["out"] == "checkpoints/linker"
    assert defaults["data"] == "spider_train,bird_train"
    assert defaults["lr"] == 2e-5 and defaults["negatives"] == 12


# ---- Harsh's prompt format (generator.prompt_format: harsh)


def test_harsh_schema_text_keeps_subset_and_its_foreign_keys():
    from approach3_linking.generator import harsh_schema_text

    subset = {"Singer": ["Singer_ID", "Name"], "Singer_In_Concert": ["Concert_ID", "Singer_ID"]}
    assert harsh_schema_text(ENTRY, subset) == (
        "CREATE TABLE Singer (Singer_ID number primary key, Name text);\n"
        "CREATE TABLE Singer_In_Concert (Concert_ID number primary key, Singer_ID number primary key);\n"
        "-- foreign keys: Singer_In_Concert.Singer_ID = Singer.Singer_ID")


def test_harsh_schema_text_full_and_empty_column_list():
    from approach1_qwen.schema import schema_text as full_text
    from approach3_linking.generator import harsh_schema_text

    assert harsh_schema_text(ENTRY, None) == full_text(ENTRY)
    assert harsh_schema_text(ENTRY, {"stadium": []}) == "CREATE TABLE Stadium (Stadium_ID number primary key, Capacity number);"


def make_harsh_model(monkeypatch, schema):
    import approach1_qwen.schema

    monkeypatch.setattr(model_module, "load_schemas", lambda path: {"concerts": schema})
    monkeypatch.setattr(approach1_qwen.schema, "load_schemas", lambda dataset, split: {"concerts": ENTRY})
    config = {"dataset": "spider", "pruning": {"tau_t": 0.5, "tau_c": 0.5},
              "generator": {"prompt_format": "harsh"}, "inference": {"schema": "linked"}}
    generator = FakeGenerator()
    scores = {"singer": 0.9, "singer.name": 0.9}
    return model_module.LinkingTextToSQL(config, scorer=lambda q, e, s: scores, generator=generator), generator


def test_model_with_harsh_prompt(monkeypatch, schema):
    from approach1_qwen.prompt import SYSTEM

    model, generator = make_harsh_model(monkeypatch, schema)
    model.predict("Names of singers?", "concerts")
    assert generator.messages[0]["content"] == SYSTEM
    assert generator.messages[1]["content"] == (
        "Database schema:\nCREATE TABLE Singer (Singer_ID number primary key, Name text);\n\n"
        "Question: Names of singers?")


def test_repair_shows_the_failed_query_and_error(monkeypatch, schema):
    model, generator = make_harsh_model(monkeypatch, schema)
    assert model.repair("Names?", "concerts", "SELECT nme FROM singer", "Error: no such column: nme") == "SELECT 1"
    assert generator.messages[-2] == {"role": "assistant", "content": "SELECT nme FROM singer"}
    assert generator.messages[-1]["content"].startswith("That query failed.\nError: no such column: nme")


def test_linked_tables(monkeypatch, schema):
    model, _ = make_model(monkeypatch, schema)
    assert model.linked_tables("Names of singers?", "concerts") == ["Singer"]
    full, _ = make_model(monkeypatch, schema, mode="full")
    assert full.linked_tables("?", "concerts") == ["Singer", "Concert", "Singer_In_Concert", "Stadium"]


def test_unknown_prompt_format_is_rejected(monkeypatch, schema):
    from approach3_linking.generator import PromptBuilder

    with pytest.raises(ValueError):
        PromptBuilder({"generator": {"prompt_format": "other"}}, "spider", "dev")
