"""Tests for approach2_t5 train.py, model.py and predict.py. No network, no model downloads."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from approach2_t5 import model as model_module
from approach2_t5 import predict, train
from approach2_t5.preprocess import load_config
from common import paths

CONFIG_PATH = os.path.join(paths.REPO_DIR, "configs", "t5_spider_base.yaml")


# --- config -----------------------------------------------------------------


def test_repo_config_matches_the_baseline_decisions():
    config = load_config(CONFIG_PATH)
    assert config["model_checkpoint"] == "google/flan-t5-base"
    assert config["schema"]["include_keys"] is False
    assert config["training"]["max_input_length"] == 512
    assert config["training"]["max_target_length"] == 256
    assert not config["training"].get("fp16")
    train.check_config(config)


def test_smoke_overrides():
    config = load_config(CONFIG_PATH)
    original = json.dumps(config, sort_keys=True)
    smoke = train.apply_smoke_overrides(config)

    assert smoke["model_checkpoint"] == "google/flan-t5-small"
    assert smoke["experiment_name"] == "t5_spider_base_smoke"
    t = smoke["training"]
    assert (t["max_train_examples"], t["max_val_examples"]) == (64, 32)
    assert 0 < t["max_steps"] <= 20
    assert t["eval_strategy"] == "steps" and t["eval_steps"] <= t["max_steps"]
    # Untouched settings are kept, and the input config is not modified.
    assert t["learning_rate"] == config["training"]["learning_rate"]
    assert t["max_input_length"] == config["training"]["max_input_length"]
    assert smoke["schema"] == config["schema"] and smoke["seed"] == config["seed"]
    assert json.dumps(config, sort_keys=True) == original
    train.check_config(smoke)


def test_smoke_flag_is_applied(monkeypatch):
    captured = {}
    monkeypatch.setattr(train, "train", lambda config, resume=False: captured.update(config=config, resume=resume))
    train.main(["--config", CONFIG_PATH, "--smoke", "--resume"])
    assert captured["config"]["model_checkpoint"] == "google/flan-t5-small"
    assert captured["resume"] is True

    train.main(["--config", CONFIG_PATH])
    assert captured["config"]["model_checkpoint"] == "google/flan-t5-base"
    assert captured["resume"] is False


def test_fp16_is_rejected():
    with pytest.raises(ValueError, match="fp16"):
        train.check_config({"training": {"fp16": True}})


def fake_gpu(monkeypatch, capability, has_emulation_flag):
    """Mock a CUDA device with the given compute capability.

    Like real torch, is_bf16_supported() says True for any CUDA GPU when
    emulation counts, and only for capability >= 8.0 natively.
    """
    native = capability >= (8, 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    if has_emulation_flag:
        def is_bf16_supported(including_emulation=True):
            return True if including_emulation else native
    else:
        def is_bf16_supported():  # older torch: no argument; emulation counts
            return True
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", is_bf16_supported)


@pytest.mark.parametrize("has_emulation_flag", [True, False])
@pytest.mark.parametrize(
    "capability, expected",
    [((7, 5), "fp32"),   # T4: bf16 only emulated
     ((7, 0), "fp32"),   # V100
     ((6, 0), "fp32"),   # P100
     ((8, 0), "bf16"),   # A100
     ((8, 9), "bf16"),   # L4
     ((9, 0), "bf16")],  # H100
)
def test_choose_precision_needs_native_bf16(monkeypatch, capability, expected, has_emulation_flag):
    fake_gpu(monkeypatch, capability, has_emulation_flag)
    assert train.choose_precision() == expected


def test_choose_precision_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert train.choose_precision() == "fp32"


def test_training_args_select_by_execution_accuracy(tmp_path):
    config = train.apply_smoke_overrides(load_config(CONFIG_PATH))
    args = train.build_training_args(config, str(tmp_path), "fp32")
    assert args.metric_for_best_model == "execution_accuracy"
    assert args.greater_is_better and args.load_best_model_at_end
    assert args.predict_with_generate and args.generation_num_beams == 1
    assert not args.fp16 and not args.bf16
    assert args.seed == 42 and args.save_total_limit == 2
    assert args.warmup_steps == config["training"]["warmup_ratio"]  # < 1 means a ratio in transformers 5


def test_warmup_steps():
    assert train.warmup_steps({"warmup_ratio": 0.05}) == 0.05
    assert train.warmup_steps({"warmup_steps": 100}) == 100
    assert train.warmup_steps({}) == 0
    with pytest.raises(ValueError):
        train.warmup_steps({"warmup_ratio": 0.1, "warmup_steps": 10})
    with pytest.raises(ValueError):
        train.warmup_steps({"warmup_ratio": 1.5})


def test_find_resume_checkpoint(tmp_path):
    assert train.find_resume_checkpoint(str(tmp_path / "missing")) is None
    assert train.find_resume_checkpoint(str(tmp_path)) is None
    for step in (4, 12, 8):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert os.path.basename(train.find_resume_checkpoint(str(tmp_path))) == "checkpoint-12"


# --- tokenization -----------------------------------------------------------


class SpaceTokenizer:
    """Splits on spaces into fake ids and appends EOS (id 1), like T5."""

    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[10 + len(w) for w in t.split()] + [1] for t in texts]}


def test_tokenize_examples_truncates_and_keeps_eos():
    examples = [{"input_text": "a bb ccc dddd", "target_text": "x y"},
                {"input_text": "a", "target_text": "x y z w"}]
    features, counts = train.tokenize_examples(SpaceTokenizer(), examples, max_input_length=3, max_target_length=4)
    assert features[0]["input_ids"] == [11, 12, 1]
    assert features[0]["attention_mask"] == [1, 1, 1]
    assert features[0]["labels"] == [11, 11, 1]
    assert features[1]["labels"] == [11, 11, 11, 1]
    assert counts == {"inputs_truncated": 1, "targets_truncated": 1}


# --- validation metric ------------------------------------------------------


class DecodeTokenizer:
    pad_token_id = 0

    def batch_decode(self, sequences, skip_special_tokens, clean_up_tokenization_spaces):
        assert clean_up_tokenization_spaces is False
        return [" ".join(f"t{int(i)}" for i in seq if i != 0) + " " for seq in sequences]


def test_val_metric_scores_only_predicted_ids(tmp_path, monkeypatch):
    calls = {}

    def fake_evaluate(pred_file, dataset, split, approach, setting, save, **kwargs):
        calls.update(pred_file=pred_file, dataset=dataset, split=split, save=save)
        # The full split: two predicted questions plus one that was not predicted.
        return {}, [{"id": "a", "correct": True, "ran": True},
                    {"id": "b", "correct": False, "ran": True},
                    {"id": "c", "correct": False, "ran": False}]

    import eval.evaluate
    monkeypatch.setattr(eval.evaluate, "evaluate", fake_evaluate)

    metric = train.ValExecutionAccuracy(DecodeTokenizer(), ["a", "b"], "spider", "val", str(tmp_path))
    predictions = np.array([[5, 6, -100], [7, 0, -100]])  # -100 is gather padding

    class EvalPrediction:
        pass

    ep = EvalPrediction()
    ep.predictions = predictions
    result = metric(ep)

    assert result == {"execution_accuracy": 50.0, "execution_success_rate": 100.0}
    assert calls["save"] is False and calls["split"] == "val"
    rows = [json.loads(line) for line in open(calls["pred_file"], encoding="utf-8")]
    assert rows == [{"id": "a", "pred_sql": "t5 t6"}, {"id": "b", "pred_sql": "t7"}]
    history = [json.loads(line) for line in open(tmp_path / "val_history.jsonl", encoding="utf-8")]
    assert history[0]["execution_accuracy"] == 50.0


# --- predictions file -------------------------------------------------------


def test_write_predictions_format(tmp_path):
    path = tmp_path / "sub" / "preds.jsonl"
    train.write_predictions(str(path), ["spider_dev_0", "spider_dev_1"], ["SELECT 1", "SELECT `a` < 2"])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": "spider_dev_0", "pred_sql": "SELECT 1"},
        {"id": "spider_dev_1", "pred_sql": "SELECT `a` < 2"},
    ]


def test_write_predictions_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        train.write_predictions(str(tmp_path / "p.jsonl"), ["a"], [])


def test_predict_run_writes_file_and_passes_no_save(tmp_path, monkeypatch):
    rows = [{"id": "spider_dev_0", "question": "q0", "db_id": "d", "evidence": None},
            {"id": "spider_dev_1", "question": "q1", "db_id": "d", "evidence": None}]
    data = tmp_path / "spider_dev.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(paths, "jsonl_path", lambda dataset, split: str(data))

    class FakeModel:
        def __init__(self, checkpoint, config, dataset=None, split="dev", batch_size=16):
            self.args = (checkpoint, dataset, split)

        def predict_batch(self, examples, num_candidates=1):
            return [[f"SELECT '{e['question']}'"] for e in examples]

    evaluated = {}

    def fake_evaluate(pred_file, dataset, split, approach, setting, save, notes=""):
        evaluated.update(pred_file=pred_file, dataset=dataset, split=split,
                         approach=approach, setting=setting, save=save)
        return {"execution_accuracy": 0.0}, []

    import eval.evaluate
    monkeypatch.setattr(model_module, "T5TextToSQL", FakeModel)
    monkeypatch.setattr(eval.evaluate, "evaluate", fake_evaluate)
    out = tmp_path / "preds.jsonl"
    predict.main(["--config", CONFIG_PATH, "--checkpoint", "ckpt", "--dataset", "spider",
                  "--split", "dev", "--no_save", "--out", str(out)])

    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == [
        {"id": "spider_dev_0", "pred_sql": "SELECT 'q0'"},
        {"id": "spider_dev_1", "pred_sql": "SELECT 'q1'"},
    ]
    assert evaluated == {"pred_file": str(out), "dataset": "spider", "split": "dev",
                         "approach": "t5", "setting": "base_selfcorrect_off", "save": False}


def test_default_predictions_path():
    path = predict.default_predictions_path({"experiment_name": "exp"}, "spider", "dev")
    assert path.replace("\\", "/").endswith("outputs/exp/predictions/spider_dev.jsonl")


# --- T5TextToSQL ------------------------------------------------------------


class GenTokenizer:
    """Records the texts it encodes. Each distinct text gets one id (its index in
    ``seen``), and candidate r of the text with id i decodes to "sql<i>-<r>"."""

    def __init__(self):
        self.encoded = []
        self.seen = []

    def text_id(self, text):
        if text not in self.seen:
            self.seen.append(text)
        return self.seen.index(text)

    def __call__(self, texts, max_length, truncation, padding, return_tensors):
        self.encoded.append({"texts": list(texts), "max_length": max_length, "truncation": truncation})
        ids = torch.tensor([[self.text_id(t)] for t in texts])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

    def batch_decode(self, sequences, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and clean_up_tokenization_spaces is False
        return [f" sql{int(s[0])}-{int(s[1])} " for s in sequences]


class GenModel:
    def __init__(self):
        self.generate_kwargs = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        self.generate_kwargs.append(kwargs)
        n = kwargs["num_return_sequences"]
        # For input i, candidate rank r: [i, r]. Grouped per input, best first.
        return torch.tensor([[int(i), r] for i in input_ids[:, 0] for r in range(n)])


@pytest.fixture
def t5_model(monkeypatch):
    tokenizer, model = GenTokenizer(), GenModel()
    monkeypatch.setattr(model_module, "load_tokenizer_and_model", lambda ckpt: (tokenizer, model))
    built = []

    class FakeSchemaText:
        def __init__(self, dataset, split, options):
            self.options = options
            self.cache = {}

        def __call__(self, db_id):
            if db_id not in self.cache:
                built.append(db_id)
                self.cache[db_id] = f"{db_id}_tbl: c"
            return self.cache[db_id]

    monkeypatch.setattr(model_module, "SchemaTextBuilder", FakeSchemaText)
    config = load_config(CONFIG_PATH)
    m = model_module.T5TextToSQL("ckpt", config, device="cpu")
    return m, tokenizer, model, built


def test_predict_builds_training_format_and_uses_beams(t5_model):
    m, tokenizer, model, built = t5_model
    out = m.predict("How many?", "db1", evidence="hint", num_candidates=1)
    assert out == ["sql0-0"]
    assert tokenizer.encoded[0]["texts"] == ["How many? | evidence: hint | db1 | db1_tbl: c"]
    assert tokenizer.encoded[0]["max_length"] == 512 and tokenizer.encoded[0]["truncation"]
    assert model.generate_kwargs[0]["num_beams"] == 4  # config num_beams
    assert model.generate_kwargs[0]["num_return_sequences"] == 1
    assert model.generate_kwargs[0]["max_new_tokens"] == 256
    assert m.schema_text.options.include_keys is False


def test_predict_more_candidates_than_beams(t5_model):
    m, _, model, _ = t5_model
    out = m.predict("q", "db1", num_candidates=6)
    assert out == [f"sql0-{r}" for r in range(6)]
    assert model.generate_kwargs[-1]["num_beams"] == 6
    assert model.generate_kwargs[-1]["num_return_sequences"] == 6


def test_predict_batch_keeps_order_and_caches_schema(t5_model):
    m, tokenizer, _, built = t5_model
    examples = [{"question": "a much longer question here", "db_id": "db1"},
                {"question": "short", "db_id": "db2"},
                {"question": "mid size q", "db_id": "db1", "evidence": None}]
    out = m.predict_batch(examples, num_candidates=2, batch_size=2)
    assert len(tokenizer.encoded) == 2  # 3 questions in batches of 2
    # Each result belongs to its own input (batches are length-sorted internally).
    for example, candidates in zip(examples, out):
        text_id = tokenizer.text_id(m.build_input(example["question"], example["db_id"], example.get("evidence")))
        assert candidates == [f"sql{text_id}-0", f"sql{text_id}-1"]
    assert sorted(built) == ["db1", "db2"]  # schema built once per db_id


def test_predict_rejects_zero_candidates(t5_model):
    m = t5_model[0]
    with pytest.raises(ValueError):
        m.predict("q", "db1", num_candidates=0)
