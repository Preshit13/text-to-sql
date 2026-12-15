"""Predict a split with execution-guided inference settings for a T5 checkpoint.

Run from the repo root::

    python -m approach2_t5.eval_inference --config configs/t5_spiderbird_retrieval.yaml \
        --checkpoint outputs/t5_spiderbird_retrieval/best --dataset spider --split dev \
        --setting spiderbird_retrieval_fallback [--device cuda] [--limit 10]

Settings (approach2_t5/self_correction.py has the details):

- spiderbird_retrieval_selfcorrect_off: the first beam candidate (no execution), as
  approach2_t5.predict, here for a baseline on the same candidates (e.g. with --limit).
- spiderbird_retrieval_fallback: ``--num_candidates`` (4) beam candidates, the first that
  runs; empty candidates are skipped. If none runs, the first candidate.
- spiderbird_retrieval_selfcorrect_on: the fallback, then, if no candidate runs,
  error-guided repair of the candidates (self_correction.self_correct).
- all: the three above from one beam search (decoding is the slow part).

The beam search runs once with ``num_beams = max(inference.num_beams, num_candidates)``.
Writes outputs/<experiment_name>/predictions/<dataset>_<split>_<setting>.jsonl, one
{"id", "pred_sql", "source"} per line (``source`` says which candidate was used), which
eval.evaluate scores. With --limit N the file name ends in _limitN, so a partial run never
looks like a full one. Nothing is scored or added to results.csv here; see the README.
"""

from __future__ import annotations

import argparse
import collections
import os
from typing import Any, Mapping, Sequence

from approach2_t5.predict import default_predictions_path
from approach2_t5.preprocess import load_config
from approach2_t5.self_correction import fallback, self_correct
from common import paths
from common.io_utils import read_jsonl, write_jsonl
from common.schema import load_schemas

SETTINGS = [
    "spiderbird_retrieval_selfcorrect_off",
    "spiderbird_retrieval_fallback",
    "spiderbird_retrieval_selfcorrect_on",
]


def predictions_path(config: Mapping[str, Any], dataset: str, split: str, setting: str,
                     limit: int | None = None) -> str:
    """outputs/<experiment_name>/predictions/<dataset>_<split>_<setting>[_limitN].jsonl"""
    base = default_predictions_path(config, dataset, split)[: -len(".jsonl")]
    return f"{base}_{setting}{f'_limit{limit}' if limit else ''}.jsonl"


def choose(setting: str, candidates: Sequence[str], db_path: str, schema) -> tuple[str, str]:
    """(sql, source) for one question under ``setting``."""
    if setting == "spiderbird_retrieval_selfcorrect_off":
        return (candidates[0] if candidates else ""), "beam 0"
    if setting == "spiderbird_retrieval_fallback":
        sql, source, _ = fallback(candidates, db_path)
        return sql, source
    if setting == "spiderbird_retrieval_selfcorrect_on":
        sql, source, _ = self_correct(candidates, db_path, schema)
        return sql, source
    raise ValueError(f"unknown setting {setting!r}")


def run(
    model,
    config: Mapping[str, Any],
    dataset: str,
    split: str,
    settings: Sequence[str],
    num_candidates: int = 4,
    limit: int | None = None,
) -> dict[str, str]:
    """Predict ``dataset``/``split`` once and write one predictions file per setting.

    Args:
        model: Anything with ``predict_batch(rows, num_candidates=N)`` (T5TextToSQL).

    Returns:
        setting -> path of the predictions file written.
    """
    rows = read_jsonl(paths.jsonl_path(dataset, split))
    if limit:
        rows = rows[:limit]
    schemas = load_schemas(paths.tables_json(dataset, split))
    all_candidates = model.predict_batch(rows, num_candidates=num_candidates)

    written = {}
    for setting in settings:
        out, sources = [], collections.Counter()
        for row, candidates in zip(rows, all_candidates):
            db = paths.db_path(dataset, row["db_id"], split)
            sql, source = choose(setting, list(candidates), db, schemas[row["db_id"]])
            out.append({"id": row["id"], "pred_sql": sql, "source": source})
            sources[source] += 1
        path = predictions_path(config, dataset, split, setting, limit)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_jsonl(path, out)
        written[setting] = path
        print(f"{setting}: wrote {len(out)} predictions to {path}")
        print(f"  chosen from: {dict(sorted(sources.items()))}")
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="the experiment YAML the checkpoint was trained with")
    parser.add_argument("--checkpoint", required=True, help="saved model dir, e.g. outputs/<experiment>/best")
    parser.add_argument("--dataset", choices=["spider", "bird"], help="default: the config's dataset")
    parser.add_argument("--split", default="dev", choices=["train", "val", "dev", "test"])
    parser.add_argument("--setting", required=True, choices=SETTINGS + ["all"])
    parser.add_argument("--device", help="cuda, cpu, ...; default cuda if available")
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick check)")
    parser.add_argument("--num_candidates", type=int, default=4, help="beam candidates per question")
    parser.add_argument("--batch_size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, str]:
    args = parse_args(argv)
    from approach2_t5.model import T5TextToSQL

    config = load_config(args.config)
    dataset = args.dataset or config["dataset"]
    model = T5TextToSQL(args.checkpoint, config, dataset=dataset, split=args.split,
                        device=args.device, batch_size=args.batch_size)
    settings = SETTINGS if args.setting == "all" else [args.setting]
    return run(model, config, dataset, args.split, settings, args.num_candidates, args.limit)


if __name__ == "__main__":
    main()
