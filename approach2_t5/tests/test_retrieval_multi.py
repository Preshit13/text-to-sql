"""Tests for table retrieval in T5 inputs and for multi-dataset training.

No network and no model downloads: a word-overlap embedder and a whitespace
tokenizer stand in for the real ones, and common.paths points at tiny fake data.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from approach2_t5 import model as model_module
from approach2_t5 import predict, train
from approach2_t5.preprocess import (
    RetrievalOptions,
    build_examples,
    format_input,
    load_config,
    normalize_sql,
    train_datasets,
    val_datasets,
)
from common import paths
from common.schema import parse_schema, serialize_schema
from shared.tests.test_retrieval import WordOverlapEmbedder

BASE_CONFIG = os.path.join(paths.REPO_DIR, "configs", "t5_spider_base.yaml")
NEW_CONFIG = os.path.join(paths.REPO_DIR, "configs", "t5_spiderbird_retrieval.yaml")

STORE = {
    "db_id": "store",
    "table_names_original": ["customer", "orders", "product", "supplier"],
    "column_names_original": [
        [-1, "*"],
        [0, "customer_id"], [0, "name"], [0, "city"],
        [1, "order_id"], [1, "customer_id"], [1, "amount"],
        [2, "product_id"], [2, "title"], [2, "price"],
        [3, "supplier_id"], [3, "company"], [3, "country"],
    ],
    "column_types": ["text"] * 13,
    "primary_keys": [1, 4, 7, 10],
    "foreign_keys": [[5, 1]],
}
FULL_SCHEMA = serialize_schema(parse_schema(STORE))


def rows(dataset, split, n):
    questions = ["names of customers in each city", "price of every product title",
                 "company and country of each supplier", "total order amount per customer"]
    return [{"id": f"{dataset}_{split}_{i}", "dataset": dataset, "db_id": "store",
             "question": questions[i % len(questions)],
             "evidence": "city means customer city" if dataset == "bird" and i == 0 else None,
             "gold_sql": f"SELECT  {i}", "split": split} for i in range(n)]


SIZES = {("spider", "train"): 6, ("spider", "val"): 3, ("spider", "dev"): 2,
         ("bird", "train"): 5, ("bird", "val"): 4, ("bird", "dev"): 3}


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    tables = tmp_path / "tables.json"
    tables.write_text(json.dumps([STORE]), encoding="utf-8")
    for (dataset, split), n in SIZES.items():
        with open(tmp_path / f"{dataset}_{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows(dataset, split, n):
                f.write(json.dumps(row) + "\n")
    requested = []

    def tables_json(dataset, split):
        requested.append((dataset, split))
        return str(tables)

    monkeypatch.setattr(paths, "tables_json", tables_json)
    monkeypatch.setattr(paths, "jsonl_path", lambda d, s: str(tmp_path / f"{d}_{s}.jsonl"))
    return requested


class FakeTokenizer:
    """Whitespace tokens. Supports the single-text call retrieval uses
    (EOS counted with add_special_tokens) and the batch call training and
    generation use."""

    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.encoded = []

    def __call__(self, text, add_special_tokens=True, max_length=None, truncation=False,
                 padding=False, return_tensors=None):
        if isinstance(text, str):
            return {"input_ids": [5] * len(text.split()) + ([1] if add_special_tokens else [])}
        if return_tensors == "pt":  # T5TextToSQL.predict_batch
            self.encoded.append(list(text))
            ids = torch.arange(len(text)).unsqueeze(1)

            class Batch(dict):
                def to(self, device):
                    return self

            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))
        return {"input_ids": [[5] * len(t.split()) + [1] for t in text]}

    def batch_decode(self, sequences, **kwargs):
        return ["SELECT 1" for _ in sequences]


class FakeModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        return torch.zeros((input_ids.shape[0] * kwargs["num_return_sequences"], 2), dtype=torch.long)


def config(retrieval=None, max_input_length=24, **extra):
    c = {"experiment_name": "test", "dataset": "spider", "model_checkpoint": "fake",
         "seed": 42, "schema": {}, "training": {"max_input_length": max_input_length}}
    if retrieval is not None:
        c["retrieval"] = retrieval
    c.update(extra)
    return c


ADAPTIVE = {"enabled": True, "mode": "adaptive"}


# --- config options ---------------------------------------------------------


def test_retrieval_is_off_without_the_section():
    assert RetrievalOptions.from_config({}) == RetrievalOptions()
    assert RetrievalOptions.from_config({}).enabled is False
    assert RetrievalOptions.from_config(load_config(BASE_CONFIG)).enabled is False


def test_retrieval_options_are_read_and_checked():
    options = RetrievalOptions.from_config({"retrieval": {
        "enabled": True, "mode": "fixed", "schema_budget": 448, "expand_foreign_keys": False,
        "embedding_model": "some/model"}})
    assert (options.mode, options.schema_budget, options.expand_foreign_keys,
            options.embedding_model) == ("fixed", 448, False, "some/model")
    with pytest.raises(ValueError, match="mode"):
        RetrievalOptions.from_config({"retrieval": {"enabled": True, "mode": "smart"}})
    with pytest.raises(ValueError, match="schema_budget"):
        RetrievalOptions.from_config({"retrieval": {"enabled": True, "mode": "fixed"}})


def test_dataset_lists():
    assert train_datasets({"dataset": "spider"}) == ["spider"]
    assert val_datasets({"dataset": "spider"}) == ["spider"]
    both = {"dataset": "bird", "train_datasets": ["spider", "bird"]}
    assert train_datasets(both) == ["spider", "bird"]
    assert val_datasets(both) == ["spider", "bird"]  # defaults to the training datasets
    assert val_datasets({**both, "val_datasets": "bird"}) == ["bird"]
    for bad in (["spider", "wikisql"], [], ["bird", "bird"]):
        with pytest.raises(ValueError):
            train_datasets({"dataset": "spider", "train_datasets": bad})
    with pytest.raises(ValueError):
        train.check_config({"dataset": "spider", "val_datasets": ["nope"]})


def test_new_config_matches_the_plan():
    c = load_config(NEW_CONFIG)
    train.check_config(c)
    assert c["model_checkpoint"] == "google/flan-t5-base"
    assert train_datasets(c) == ["spider", "bird"] and val_datasets(c) == ["spider", "bird"]
    assert RetrievalOptions.from_config(c) == RetrievalOptions(enabled=True, mode="adaptive")
    assert c["schema"]["include_keys"] is False
    t = c["training"]
    assert (t["max_input_length"], t["max_target_length"]) == (512, 256)
    assert t["save_total_limit"] == 1 and not t.get("fp16")


def test_base_config_is_unchanged():
    c = load_config(BASE_CONFIG)
    assert "retrieval" not in c and "train_datasets" not in c and "val_datasets" not in c


# --- inputs with retrieval ----------------------------------------------------


def test_without_retrieval_inputs_use_the_full_schema(fake_data):
    examples = build_examples("spider", "train", config())
    assert examples[0]["input_text"] == format_input(
        "names of customers in each city", "store", FULL_SCHEMA)
    assert examples[0]["target_text"] == normalize_sql("SELECT  0")


def test_adaptive_retrieval_removes_tables_only_when_needed(fake_data):
    embedder = WordOverlapEmbedder()
    trimmed = build_examples("spider", "train", config(ADAPTIVE), tokenizer=FakeTokenizer(),
                             embedder=embedder)
    text = trimmed[0]["input_text"]
    assert text.startswith("names of customers in each city | store | customer: ")
    assert "supplier:" not in text
    assert len(text.split()) + 1 <= 24

    # A limit the full input fits in: nothing removed, same as without retrieval.
    roomy = build_examples("spider", "train", config(ADAPTIVE, max_input_length=200),
                           tokenizer=FakeTokenizer(), embedder=embedder)
    assert [e["input_text"] for e in roomy] == [
        e["input_text"] for e in build_examples("spider", "train", config(max_input_length=200))]


def test_fixed_retrieval_uses_the_schema_budget(fake_data):
    fixed = {"enabled": True, "mode": "fixed", "schema_budget": 6, "expand_foreign_keys": False}
    examples = build_examples("spider", "train", config(fixed), tokenizer=FakeTokenizer(),
                              embedder=WordOverlapEmbedder())
    assert examples[2]["input_text"].endswith("| store | supplier: supplier_id, company, country")


def test_evidence_reaches_the_input_with_retrieval(fake_data):
    examples = build_examples("bird", "train", config(ADAPTIVE), tokenizer=FakeTokenizer(),
                              embedder=WordOverlapEmbedder())
    assert examples[0]["input_text"].startswith(
        "names of customers in each city | evidence: city means customer city | store | ")


def test_table_embeddings_computed_once_per_database(fake_data):
    embedder = WordOverlapEmbedder()
    build_examples("spider", "train", config(ADAPTIVE), tokenizer=FakeTokenizer(), embedder=embedder)
    # One call for the store tables, one batched call for all 6 questions.
    assert len(embedder.calls) == 2
    assert sorted(len(c) for c in embedder.calls) == [4, 6]


def make_t5(monkeypatch, cfg, embedder, **kwargs):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(model_module, "load_tokenizer_and_model", lambda ckpt: (tokenizer, FakeModel()))
    return model_module.T5TextToSQL("ckpt", cfg, device="cpu", embedder=embedder, **kwargs), tokenizer


@pytest.mark.parametrize("retrieval", [None, ADAPTIVE,
                                       {"enabled": True, "mode": "fixed", "schema_budget": 8}])
def test_training_and_prediction_build_the_same_inputs(fake_data, monkeypatch, retrieval):
    cfg = config(retrieval, dataset="bird")
    examples = build_examples("bird", "dev", cfg, tokenizer=FakeTokenizer(),
                              embedder=WordOverlapEmbedder())
    model, tokenizer = make_t5(monkeypatch, cfg, WordOverlapEmbedder(), dataset="bird", split="dev")
    dev_rows = rows("bird", "dev", SIZES[("bird", "dev")])

    assert model.build_inputs(dev_rows) == [e["input_text"] for e in examples]
    assert model.build_input(dev_rows[0]["question"], "store", dev_rows[0]["evidence"]) == \
        examples[0]["input_text"]
    # predict_batch feeds exactly those inputs to the model.
    model.predict_batch(dev_rows, batch_size=8)
    assert sorted(tokenizer.encoded[0]) == sorted(e["input_text"] for e in examples)


def test_prediction_with_retrieval_uses_the_requested_split(fake_data, monkeypatch):
    make_t5(monkeypatch, config(ADAPTIVE, dataset="spider"), WordOverlapEmbedder(),
            dataset="bird", split="dev")
    assert ("bird", "dev") in fake_data and ("spider", "dev") not in fake_data


def test_predict_cli_on_bird_dev_with_the_new_config(tmp_path, monkeypatch):
    seen = {}

    class Model:
        def __init__(self, checkpoint, config, dataset=None, split="dev", batch_size=16):
            seen.update(dataset=dataset, split=split, retrieval=config["retrieval"]["enabled"])

        def predict_batch(self, examples, num_candidates=1):
            return [["SELECT 1"] for _ in examples]

    data = tmp_path / "bird_dev.jsonl"
    data.write_text(json.dumps(rows("bird", "dev", 1)[0]) + "\n", encoding="utf-8")
    monkeypatch.setattr(paths, "jsonl_path", lambda d, s: str(data))
    monkeypatch.setattr(model_module, "T5TextToSQL", Model)
    import eval.evaluate
    monkeypatch.setattr(eval.evaluate, "evaluate", lambda *a, **k: ({}, []))

    predict.main(["--config", NEW_CONFIG, "--checkpoint", "ckpt", "--split", "dev", "--no_save",
                  "--out", str(tmp_path / "p.jsonl")])
    assert seen == {"dataset": "bird", "split": "dev", "retrieval": True}


# --- multiple datasets ------------------------------------------------------


def test_single_dataset_build_is_unchanged(fake_data):
    cfg = config()
    train_examples, val_parts = train.build_datasets(cfg)
    assert [e["id"] for e in train_examples] == [f"spider_train_{i}" for i in range(6)]  # file order
    assert [d for d, _ in val_parts] == ["spider"]
    assert [e["id"] for e in val_parts[0][1]] == [f"spider_val_{i}" for i in range(3)]
    metric = train.make_val_metric(None, val_parts, "out")
    assert type(metric) is train.ValExecutionAccuracy
    assert (metric.dataset, metric.split, metric.file_prefix) == ("spider", "val", "")


def test_multi_dataset_build_combines_and_shuffles_with_the_seed(fake_data):
    cfg = config(train_datasets=["spider", "bird"], val_datasets=["spider", "bird"])
    first, val_parts = train.build_datasets(cfg)
    again, _ = train.build_datasets(cfg)
    ids = [e["id"] for e in first]
    assert ids == [e["id"] for e in again]  # same seed, same order
    assert sorted(ids) == sorted([f"spider_train_{i}" for i in range(6)] +
                                 [f"bird_train_{i}" for i in range(5)])
    assert ids != sorted(ids, key=lambda i: (not i.startswith("spider"), int(i.split("_")[-1])))
    other, _ = train.build_datasets({**cfg, "seed": 7})
    assert [e["id"] for e in other] != ids
    assert [(d, len(e)) for d, e in val_parts] == [("spider", 3), ("bird", 4)]


def test_multi_dataset_limits(fake_data):
    cfg = config(train_datasets=["spider", "bird"], val_datasets=["spider", "bird"])
    cfg["training"].update(max_train_examples=4, max_val_examples=2)
    train_examples, val_parts = train.build_datasets(cfg)
    full, _ = train.build_datasets(config(train_datasets=["spider", "bird"]))
    assert [e["id"] for e in train_examples] == [e["id"] for e in full[:4]]  # cut after shuffling
    assert [(d, len(e)) for d, e in val_parts] == [("spider", 2), ("bird", 2)]  # per val set


def test_multi_dataset_build_with_retrieval_shares_one_embedder(fake_data, monkeypatch):
    cfg = config(ADAPTIVE, train_datasets=["spider", "bird"], val_datasets=["bird"])
    embedder = WordOverlapEmbedder()
    train_examples, val_parts = train.build_datasets(cfg, tokenizer=FakeTokenizer(), embedder=embedder)
    assert all("supplier:" not in e["input_text"] for e in train_examples
               if e["input_text"].startswith("names of customers"))
    assert [d for d, _ in val_parts] == ["bird"]


class DecodeTokenizer:
    pad_token_id = 0

    def batch_decode(self, sequences, **kwargs):
        return [f"SELECT {int(s[0])}" for s in sequences]


def test_multi_val_metric_scores_each_set_and_averages(tmp_path, monkeypatch):
    import numpy as np

    import eval.evaluate

    def fake_evaluate(pred_file, dataset, split, approach, setting, save, **kwargs):
        preds = [json.loads(line) for line in open(pred_file, encoding="utf-8")]
        # Correct when the predicted number is even.
        return {}, [{"id": p["id"], "correct": int(p["pred_sql"].split()[1]) % 2 == 0, "ran": True}
                    for p in preds]

    monkeypatch.setattr(eval.evaluate, "evaluate", fake_evaluate)
    metric = train.MultiValExecutionAccuracy(
        DecodeTokenizer(), [("spider", ["s0", "s1"]), ("bird", ["b0", "b1", "b2", "b3"])],
        "val", str(tmp_path))

    class EvalPrediction:
        predictions = np.array([[0], [2], [1], [3], [5], [4]])  # spider: 2/2, bird: 1/4

    result = metric(EvalPrediction())
    assert result["spider_execution_accuracy"] == 100.0
    assert result["bird_execution_accuracy"] == 25.0
    assert result["execution_accuracy"] == 62.5  # unweighted average, used for selection
    assert result["execution_success_rate"] == 100.0
    spider_file = tmp_path / "val_predictions" / "spider_step-0.jsonl"
    bird_file = tmp_path / "val_predictions" / "bird_step-0.jsonl"
    assert [json.loads(x)["id"] for x in spider_file.read_text().splitlines()] == ["s0", "s1"]
    assert [json.loads(x)["pred_sql"] for x in bird_file.read_text().splitlines()] == [
        "SELECT 1", "SELECT 3", "SELECT 5", "SELECT 4"]
    history = json.loads((tmp_path / "val_history.jsonl").read_text().splitlines()[0])
    assert history["execution_accuracy"] == 62.5 and history["bird_n"] == 4

    class Trainer:
        class state:
            global_step = 9
            epoch = 1.0

    metric.trainer = Trainer()
    assert all(p.trainer is metric.trainer for p in metric.parts)
    with pytest.raises(RuntimeError):
        class Short:
            predictions = np.array([[0]])
        metric(Short())


def test_train_uses_multi_dataset_selection(monkeypatch):
    # The new config selects on the averaged metric; the Trainer looks up "execution_accuracy".
    cfg = train.apply_smoke_overrides(load_config(NEW_CONFIG))
    args = train.build_training_args(cfg, "out", "fp32")
    assert args.metric_for_best_model == "execution_accuracy"
    assert cfg["train_datasets"] == ["spider", "bird"] and cfg["retrieval"]["enabled"] is True
