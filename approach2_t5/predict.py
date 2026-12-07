"""Generate SQL for a whole dataset split with a trained T5 checkpoint, then score it.

Run from the repo root::

    python -m approach2_t5.predict --config configs/t5_spider_base.yaml \
        --checkpoint outputs/t5_spider_base/best --dataset spider --split dev
    python -m approach2_t5.predict --config configs/t5_spiderbird_retrieval.yaml \
        --checkpoint outputs/t5_spiderbird_retrieval/best --dataset bird --split dev

Inputs are built as in training, including table retrieval when the config
enables it (with the tables.json of the --dataset/--split being predicted).

Writes outputs/<experiment_name>/predictions/<dataset>_<split>.jsonl (one
{"id", "pred_sql"} per line), then scores it with eval.evaluate as approach
"t5" with the setting from the config's ``inference.setting`` (e.g.
base_selfcorrect_off), which appends the metrics to results/results.csv.
Pass --no_save to only print the scores.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Mapping, Sequence

from approach2_t5.preprocess import load_config
from approach2_t5.train import write_predictions
from common import paths
from common.io_utils import read_jsonl

APPROACH = "t5"


def default_predictions_path(config: Mapping[str, Any], dataset: str, split: str) -> str:
    """outputs/<experiment_name>/predictions/<dataset>_<split>.jsonl"""
    return os.path.join(
        paths.REPO_DIR, "outputs", config["experiment_name"], "predictions", f"{dataset}_{split}.jsonl"
    )


def results_setting(config: Mapping[str, Any]) -> str:
    """The results.csv "setting": inference.setting, or the experiment name if unset."""
    return (config.get("inference") or {}).get("setting") or config["experiment_name"]


def run(
    config: Mapping[str, Any],
    checkpoint: str,
    dataset: str,
    split: str,
    save: bool = True,
    out: str | None = None,
    batch_size: int = 16,
):
    """Predict every question of ``dataset``/``split``, write the file, and score it.

    Returns eval.evaluate's ``(metrics, per_question)``.
    """
    from approach2_t5.model import T5TextToSQL
    from eval.evaluate import evaluate

    rows = read_jsonl(paths.jsonl_path(dataset, split))
    model = T5TextToSQL(checkpoint, config, dataset=dataset, split=split, batch_size=batch_size)
    candidates = model.predict_batch(rows, num_candidates=1)
    sqls = [c[0] if c else "" for c in candidates]

    pred_file = out or default_predictions_path(config, dataset, split)
    write_predictions(pred_file, [r["id"] for r in rows], sqls)
    print(f"wrote {len(sqls)} predictions to {pred_file}")

    return evaluate(
        pred_file,
        dataset,
        split,
        approach=APPROACH,
        setting=results_setting(config),
        save=save,
        notes=f"checkpoint={os.path.normpath(checkpoint)}",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="the experiment YAML the checkpoint was trained with")
    parser.add_argument("--checkpoint", required=True, help="saved model dir, e.g. outputs/<experiment>/best")
    parser.add_argument("--dataset", choices=["spider", "bird"], help="default: the config's dataset")
    parser.add_argument("--split", default="dev", choices=["train", "val", "dev", "test"])
    parser.add_argument("--out", help="predictions file (default outputs/<experiment>/predictions/...)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_save", action="store_true", help="only print the scores, don't touch results.csv")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    run(
        config,
        args.checkpoint,
        args.dataset or config["dataset"],
        args.split,
        save=not args.no_save,
        out=args.out,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
