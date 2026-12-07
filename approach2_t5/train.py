"""Full fine-tuning of T5 for text-to-SQL, with model selection by execution accuracy.

Run from the repo root::

    python -m approach2_t5.train --config configs/t5_spider_base.yaml
    python -m approach2_t5.train --config configs/t5_spider_base.yaml --resume
    python -m approach2_t5.train --config configs/t5_spider_base.yaml --smoke   # CPU, minutes

What it does:

- Builds train examples from the train split of each dataset in
  ``train_datasets`` (default ``[dataset]``) and validation examples from the
  val split of each dataset in ``val_datasets`` (default: the training
  datasets), with preprocess.build_examples, and tokenizes them, truncating at
  max_input_length / max_target_length. With several training datasets, the
  combined examples are shuffled with the config seed.
- With the config's ``retrieval:`` section enabled, inputs hold only the
  tables shared.retrieval selects (see preprocess.RetrievalInputs).
- Loads the base checkpoint with modeling.load_tokenizer_and_model ("<" and
  "`" added) and fine-tunes all parameters with Seq2SeqTrainer.
- Precision: bf16 if the GPU supports it, otherwise fp32. Never fp16.
- At every evaluation (each epoch, or every eval_steps), generates SQL for the
  val examples with greedy decoding, scores it with eval.evaluate (save=False),
  and logs val execution accuracy. The checkpoint with the best execution
  accuracy (not the lowest loss) is kept and copied to outputs/<experiment>/best/.
  With several val datasets, each is scored and reported separately
  (``<dataset>_execution_accuracy``), and selection uses their average.

Outputs, all under outputs/<experiment_name>/ (git-ignored)::

    checkpoints/checkpoint-<step>/   Trainer checkpoints, tokenizer included
                                     (save_total_limit, plus the best one)
    val_predictions/step-<step>.jsonl    (<dataset>_step-<step>.jsonl with several val sets)
    val_history.jsonl                one line per evaluation
    best/                            the selected model + tokenizer + selection.json
    config.yaml                      the config the run used

--resume continues from the latest checkpoint in checkpoints/ (model,
optimizer, scheduler, RNG and best-so-far state), for cloud notebooks that
disconnect. Without a checkpoint it starts from scratch.

--smoke switches to google/flan-t5-small, 64 train and 32 val examples (32 per
val dataset), and 8 steps, and writes to outputs/<experiment_name>_smoke/, so the whole pipeline
can be checked on a CPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from typing import Any, Mapping, Sequence

import yaml

from approach2_t5.modeling import DECODE_KWARGS, load_tokenizer_and_model
from approach2_t5.preprocess import (
    RetrievalOptions,
    build_examples,
    load_config,
    train_datasets,
    val_datasets,
)
from common import paths
from common.io_utils import write_jsonl

SMOKE_OVERRIDES: dict[str, Any] = {
    "model_checkpoint": "google/flan-t5-small",
    "training": {
        "max_train_examples": 64,
        "max_val_examples": 32,
        "max_steps": 8,
        "eval_strategy": "steps",
        "eval_steps": 4,
        "logging_steps": 1,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "max_target_length": 128,   # bounds generation time of the untrained model
        "save_total_limit": 2,
    },
}

BEST_METRIC = "execution_accuracy"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def apply_smoke_overrides(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``config`` set up for a quick CPU run (the input is not changed)."""
    smoke = copy.deepcopy(dict(config))
    smoke["experiment_name"] = f"{config['experiment_name']}_smoke"
    smoke["model_checkpoint"] = SMOKE_OVERRIDES["model_checkpoint"]
    smoke["training"] = {**(config.get("training") or {}), **SMOKE_OVERRIDES["training"]}
    return smoke


def experiment_dir(config: Mapping[str, Any]) -> str:
    """outputs/<experiment_name>/"""
    return os.path.join(paths.REPO_DIR, "outputs", config["experiment_name"])


def native_bf16_supported() -> bool:
    """True only if the GPU computes in bf16 natively (Ampere, compute capability 8.0, or newer).

    torch.cuda.is_bf16_supported() also returns True when bf16 is only emulated,
    e.g. on a T4 (7.5), where it is slow. So emulation is excluded: with
    ``including_emulation=False`` when the installed torch has that argument,
    otherwise by checking the compute capability.
    """
    import inspect

    import torch

    if not torch.cuda.is_available():
        return False
    try:
        accepts_flag = "including_emulation" in inspect.signature(torch.cuda.is_bf16_supported).parameters
    except (TypeError, ValueError):
        accepts_flag = False
    if accepts_flag:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def choose_precision() -> str:
    """"bf16" if the GPU supports it natively, otherwise "fp32". T5 is unstable in fp16, so never fp16."""
    return "bf16" if native_bf16_supported() else "fp32"


def check_config(config: Mapping[str, Any]) -> None:
    training = config.get("training") or {}
    if training.get("fp16"):
        raise ValueError("fp16 is not supported for T5 (unstable); remove training.fp16 from the config")
    if training.get("eval_strategy", "epoch") not in ("epoch", "steps"):
        raise ValueError("training.eval_strategy must be 'epoch' or 'steps'")
    if training.get("eval_strategy") == "steps" and not training.get("eval_steps"):
        raise ValueError("training.eval_strategy 'steps' needs training.eval_steps")
    # These raise ValueError for unknown datasets or invalid retrieval settings.
    train_datasets(config)
    val_datasets(config)
    RetrievalOptions.from_config(config)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def truncate_ids(ids: list[int], max_length: int, eos_id: int) -> list[int]:
    """Cut ``ids`` to ``max_length`` keeping the final end-of-sequence token, like HF truncation."""
    if len(ids) <= max_length:
        return ids
    return ids[: max_length - 1] + [eos_id]


def tokenize_examples(
    tokenizer, examples: Sequence[Mapping[str, str]], max_input_length: int, max_target_length: int
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Tokenize input/target texts, truncating at the given lengths.

    Returns the features (input_ids, attention_mask, labels) and how many
    inputs and targets were truncated.
    """
    inputs = tokenizer([e["input_text"] for e in examples], add_special_tokens=True)["input_ids"]
    targets = tokenizer([e["target_text"] for e in examples], add_special_tokens=True)["input_ids"]
    eos = tokenizer.eos_token_id
    features = []
    counts = {"inputs_truncated": 0, "targets_truncated": 0}
    for input_ids, label_ids in zip(inputs, targets):
        counts["inputs_truncated"] += len(input_ids) > max_input_length
        counts["targets_truncated"] += len(label_ids) > max_target_length
        input_ids = truncate_ids(input_ids, max_input_length, eos)
        features.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": truncate_ids(label_ids, max_target_length, eos),
            }
        )
    return features, counts


class FeatureDataset:
    """A list of tokenized examples, in the map-style Dataset form the Trainer needs."""

    def __init__(self, features: list[dict[str, list[int]]]):
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.features[index]


def limit(examples: list, n: int | None) -> list:
    """The first ``n`` examples (all of them if ``n`` is None)."""
    return examples if n is None else examples[: int(n)]


# ---------------------------------------------------------------------------
# Validation metric: execution accuracy via eval.evaluate
# ---------------------------------------------------------------------------


class ValExecutionAccuracy:
    """compute_metrics for Seq2SeqTrainer: decode generated SQL and score it with eval.evaluate.

    eval.evaluate always scores the full split and counts questions without
    a prediction as wrong, so when only some val examples are used (the
    smoke test), the accuracy is recomputed from its per-question results for
    just the predicted ids. With all val examples the two are the same.
    """

    def __init__(self, tokenizer, ids: Sequence[str], dataset: str, split: str, out_dir: str,
                 file_prefix: str = ""):
        self.tokenizer = tokenizer
        self.ids = list(ids)
        self.dataset = dataset
        self.split = split
        self.out_dir = out_dir
        self.file_prefix = file_prefix  # e.g. "bird_" when several val sets share val_predictions/
        self.trainer = None  # set after the trainer is built, for the step number

    def decode(self, predictions) -> list[str]:
        import numpy as np

        if isinstance(predictions, tuple):
            predictions = predictions[0]
        # Batches are padded with -100 when gathered; map that back to pad.
        predictions = np.where(predictions < 0, self.tokenizer.pad_token_id, predictions)
        return [s.strip() for s in self.tokenizer.batch_decode(predictions, **DECODE_KWARGS)]

    def step(self) -> int:
        return self.trainer.state.global_step if self.trainer is not None else 0

    def score(self, sqls: Sequence[str], step: int) -> tuple[dict[str, float], int, str]:
        """Write and score the predictions for this val set.

        Returns ``(metrics, number of questions scored, predictions file)``.
        """
        from eval.evaluate import evaluate

        pred_file = os.path.join(self.out_dir, "val_predictions", f"{self.file_prefix}step-{step}.jsonl")
        write_predictions(pred_file, self.ids, sqls)

        _, per_question = evaluate(pred_file, self.dataset, self.split, approach="t5",
                                   setting="val_selection", save=False)
        wanted = set(self.ids)
        scored = [q for q in per_question if q["id"] in wanted]
        metrics = {
            "execution_accuracy": 100.0 * sum(q["correct"] for q in scored) / len(scored),
            "execution_success_rate": 100.0 * sum(q["ran"] for q in scored) / len(scored),
        }
        return metrics, len(scored), pred_file

    def __call__(self, eval_prediction) -> dict[str, float]:
        sqls = self.decode(eval_prediction.predictions)
        if len(sqls) != len(self.ids):
            raise RuntimeError(f"got {len(sqls)} predictions for {len(self.ids)} val examples")
        step = self.step()
        metrics, n, pred_file = self.score(sqls, step)
        record = {"step": step, "epoch": getattr(getattr(self.trainer, "state", None), "epoch", None),
                  "n": n, **metrics, "predictions": pred_file}
        _append_history(self.out_dir, record)
        print(f"[val] step {step}: execution accuracy {metrics['execution_accuracy']:.2f} "
              f"(success {metrics['execution_success_rate']:.2f}) on {n} questions")
        return metrics


class MultiValExecutionAccuracy:
    """compute_metrics for several val sets evaluated together.

    The eval dataset is the val sets concatenated in ``parts`` order (the
    Trainer keeps that order), so predictions are split back by count. Each
    set is scored with :class:`ValExecutionAccuracy`. The returned metrics hold
    ``<dataset>_execution_accuracy`` / ``<dataset>_execution_success_rate`` per
    set, and ``execution_accuracy`` / ``execution_success_rate`` as the
    unweighted average over sets, which is what model selection uses.
    """

    def __init__(self, tokenizer, parts: Sequence[tuple[str, Sequence[str]]], split: str, out_dir: str):
        self.parts = [ValExecutionAccuracy(tokenizer, ids, dataset, split, out_dir, file_prefix=f"{dataset}_")
                      for dataset, ids in parts]
        self.out_dir = out_dir
        self._trainer = None

    @property
    def trainer(self):
        return self._trainer

    @trainer.setter
    def trainer(self, trainer) -> None:
        self._trainer = trainer
        for part in self.parts:
            part.trainer = trainer

    def __call__(self, eval_prediction) -> dict[str, float]:
        sqls = self.parts[0].decode(eval_prediction.predictions)
        total = sum(len(p.ids) for p in self.parts)
        if len(sqls) != total:
            raise RuntimeError(f"got {len(sqls)} predictions for {total} val examples")
        step = self.parts[0].step()

        metrics: dict[str, float] = {}
        files, start = {}, 0
        for part in self.parts:
            part_metrics, n, files[part.dataset] = part.score(sqls[start:start + len(part.ids)], step)
            start += len(part.ids)
            for key, value in part_metrics.items():
                metrics[f"{part.dataset}_{key}"] = value
            metrics[f"{part.dataset}_n"] = n
        for key in ("execution_accuracy", "execution_success_rate"):
            metrics[key] = sum(metrics[f"{p.dataset}_{key}"] for p in self.parts) / len(self.parts)

        record = {"step": step, "epoch": getattr(getattr(self.trainer, "state", None), "epoch", None),
                  **metrics, "predictions": files}
        _append_history(self.out_dir, record)
        per_set = ", ".join(f"{p.dataset} {metrics[f'{p.dataset}_execution_accuracy']:.2f} "
                            f"({metrics[f'{p.dataset}_n']})" for p in self.parts)
        print(f"[val] step {step}: execution accuracy {metrics['execution_accuracy']:.2f} "
              f"(average of {per_set})")
        return metrics


def _append_history(out_dir: str, record: Mapping[str, Any]) -> None:
    with open(os.path.join(out_dir, "val_history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def write_predictions(path: str, ids: Sequence[str], sqls: Sequence[str]) -> None:
    """Write a predictions file for eval.evaluate: one {"id", "pred_sql"} per line."""
    if len(ids) != len(sqls):
        raise ValueError(f"{len(ids)} ids but {len(sqls)} predictions")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_jsonl(path, [{"id": i, "pred_sql": s} for i, s in zip(ids, sqls)])


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def warmup_steps(training: Mapping[str, Any]) -> float:
    """training.warmup_ratio (a fraction < 1) or training.warmup_steps (a count), not both."""
    ratio, steps = training.get("warmup_ratio"), training.get("warmup_steps")
    if ratio is not None and steps is not None:
        raise ValueError("set training.warmup_ratio or training.warmup_steps, not both")
    if ratio is not None:
        if not 0 <= float(ratio) < 1:
            raise ValueError("training.warmup_ratio must be in [0, 1)")
        return float(ratio)
    return int(steps or 0)


def build_training_args(config: Mapping[str, Any], output_dir: str, precision: str):
    from transformers import Seq2SeqTrainingArguments

    t = config.get("training") or {}
    strategy = t.get("eval_strategy", "epoch")
    step_kwargs = {"eval_steps": t["eval_steps"], "save_steps": t["eval_steps"]} if strategy == "steps" else {}
    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        seed=int(config.get("seed", 42)),
        learning_rate=float(t.get("learning_rate", 1e-4)),
        num_train_epochs=float(t.get("num_epochs", 10)),
        max_steps=int(t.get("max_steps") or -1),
        per_device_train_batch_size=int(t.get("per_device_train_batch_size", 8)),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", 8)),
        gradient_accumulation_steps=int(t.get("gradient_accumulation_steps", 1)),
        weight_decay=float(t.get("weight_decay", 0.0)),
        # transformers 5 has no warmup_ratio; a warmup_steps value below 1 is a ratio.
        warmup_steps=warmup_steps(t),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        bf16=precision == "bf16",
        fp16=False,
        eval_strategy=strategy,
        save_strategy=strategy,
        save_total_limit=int(t.get("save_total_limit", 2)),
        load_best_model_at_end=True,
        metric_for_best_model=BEST_METRIC,
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=int(t.get("max_target_length", 256)),
        generation_num_beams=1,          # greedy decoding for model selection
        logging_steps=int(t.get("logging_steps", 50)),
        report_to="none",
        **step_kwargs,
    )


def find_resume_checkpoint(checkpoint_dir: str) -> str | None:
    """The latest checkpoint-<step> folder in ``checkpoint_dir``, or None."""
    from transformers.trainer_utils import get_last_checkpoint

    if not os.path.isdir(checkpoint_dir):
        return None
    return get_last_checkpoint(checkpoint_dir)


def build_datasets(
    config: Mapping[str, Any], tokenizer=None, embedder=None
) -> tuple[list[dict[str, str]], list[tuple[str, list[dict[str, str]]]]]:
    """Train examples and the val examples of each val dataset.

    Train: the train split of every dataset in ``train_datasets``, in that
    order. With more than one dataset, the combined list is shuffled with the
    config seed, so that ``max_train_examples`` takes a mix. Then
    ``max_train_examples`` is applied.

    Val: ``[(dataset, examples), ...]`` for ``val_datasets``, each cut to
    ``max_val_examples``.

    With retrieval enabled, ``tokenizer`` counts tokens and one embedder is
    shared by all splits (created here if not given).
    """
    t = config.get("training") or {}
    if embedder is None and RetrievalOptions.from_config(config).enabled:
        from shared.retrieval import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(RetrievalOptions.from_config(config).embedding_model)

    datasets = train_datasets(config)
    train_examples: list[dict[str, str]] = []
    for dataset in datasets:
        examples = build_examples(dataset, "train", config, tokenizer=tokenizer, embedder=embedder)
        print(f"train: {len(examples)} {dataset} examples")
        train_examples += examples
    if len(datasets) > 1:
        random.Random(int(config.get("seed", 42))).shuffle(train_examples)
    train_examples = limit(train_examples, t.get("max_train_examples"))

    val_parts = []
    for dataset in val_datasets(config):
        examples = build_examples(dataset, "val", config, tokenizer=tokenizer, embedder=embedder)
        val_parts.append((dataset, limit(examples, t.get("max_val_examples"))))
    return train_examples, val_parts


def make_val_metric(tokenizer, val_parts: Sequence[tuple[str, Sequence[Mapping[str, str]]]], out_dir: str):
    """ValExecutionAccuracy for one val set (unchanged behavior), MultiValExecutionAccuracy for several."""
    if len(val_parts) == 1:
        dataset, examples = val_parts[0]
        return ValExecutionAccuracy(tokenizer, [e["id"] for e in examples], dataset, "val", out_dir)
    return MultiValExecutionAccuracy(
        tokenizer, [(dataset, [e["id"] for e in examples]) for dataset, examples in val_parts], "val", out_dir
    )


def train(config: Mapping[str, Any], resume: bool = False) -> str:
    """Fine-tune per ``config``. Returns the path of the saved best model."""
    import torch
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, set_seed

    check_config(config)
    t = config.get("training") or {}
    max_in, max_out = int(t.get("max_input_length", 512)), int(t.get("max_target_length", 256))
    out_dir = experiment_dir(config)
    checkpoint_dir = os.path.join(out_dir, "checkpoints")
    if not resume and find_resume_checkpoint(checkpoint_dir):
        raise SystemExit(
            f"{checkpoint_dir} already has checkpoints. Use --resume to continue that run, "
            f"or move/delete {out_dir} to start over."
        )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(config), f, sort_keys=False)

    precision = choose_precision()
    print(f"HF_HOME = {os.environ.get('HF_HOME', '(not set: default cache)')}")
    print(f"experiment {config['experiment_name']}: {config['model_checkpoint']}, precision {precision}, "
          f"device {'cuda' if torch.cuda.is_available() else 'cpu'}")

    set_seed(int(config.get("seed", 42)))
    tokenizer, model = load_tokenizer_and_model(config["model_checkpoint"])

    train_examples, val_parts = build_datasets(config, tokenizer)
    val_examples = [e for _, examples in val_parts for e in examples]
    train_features, train_counts = tokenize_examples(tokenizer, train_examples, max_in, max_out)
    val_features, val_counts = tokenize_examples(tokenizer, val_examples, max_in, max_out)
    print(f"train {len(train_features)} examples {train_counts}; val {len(val_features)} examples {val_counts}")

    metric = make_val_metric(tokenizer, val_parts, out_dir)
    trainer = Seq2SeqTrainer(
        model=model,
        args=build_training_args(config, checkpoint_dir, precision),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        train_dataset=FeatureDataset(train_features),
        eval_dataset=FeatureDataset(val_features),
        processing_class=tokenizer,  # saved with every checkpoint
        compute_metrics=metric,
    )
    metric.trainer = trainer

    resume_from = None
    if resume:
        resume_from = find_resume_checkpoint(checkpoint_dir)
        print(f"resuming from {resume_from}" if resume_from else
              f"--resume: no checkpoint in {checkpoint_dir}, starting from scratch")
    trainer.train(resume_from_checkpoint=resume_from)

    # load_best_model_at_end: trainer.model is now the best checkpoint by val execution accuracy.
    best_dir = os.path.join(out_dir, "best")
    trainer.save_model(best_dir)
    selection = {
        "metric": f"val {BEST_METRIC} (greedy)"
                  + (f", average over {val_datasets(config)}" if len(val_datasets(config)) > 1 else ""),
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "base_checkpoint": config["model_checkpoint"],
        "global_step": trainer.state.global_step,
    }
    with open(os.path.join(best_dir, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
    print(f"best model: {selection['best_checkpoint']} (val {BEST_METRIC} {selection['best_metric']}) "
          f"-> saved to {best_dir}")
    return best_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="experiment YAML in configs/")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the latest checkpoint in outputs/<experiment>/checkpoints/")
    parser.add_argument("--smoke", action="store_true",
                        help="flan-t5-small, 64 train / 32 val examples, 8 steps (CPU pipeline check)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
