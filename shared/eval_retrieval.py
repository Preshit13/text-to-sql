"""Evaluate table retrieval: how often it keeps the gold tables, and how short inputs get.

For each question, the gold tables come from the gold SQL
(``approach3_linking.labels.extract_links``). Questions whose SQL can't be
parsed are skipped and counted. Each setting is reported as:

* strict recall: % of questions where every gold table is selected
* table recall: % of all gold tables that are selected
* tables: average number of tables kept / in the full schema
* > 512: % of full T5 inputs (``approach2_t5.preprocess.format_input``, schema
  with keys and types off) that are still longer than 512 tokens
* p95 tok: 95th percentile of the full T5 input length

Settings: the full schema (no retrieval), top_k = 1..5, schema token
budgets of 384, 448, and 512, and the adaptive budget ("adaptive 512"): tables
are added while the full T5 input, EOS included, stays within 512 tokens, and
nothing is removed when the full schema already fits. Foreign-key bridge expansion is on unless
``--no-fk`` is given. Tokens are counted with the flan-t5-base tokenizer as
loaded by ``approach2_t5.modeling.load_tokenizer``.

CLI (from the repo root)::

    python -m shared.eval_retrieval --dataset spider --split dev
    python -m shared.eval_retrieval --dataset bird --split dev
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from approach2_t5.preprocess import format_input
from approach3_linking.labels import extract_links
from common import paths
from common.io_utils import read_jsonl
from common.schema import serialize_schema
from shared.retrieval import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder, TableRetriever

TOP_KS = (1, 2, 3, 4, 5)
TOKEN_BUDGETS = (384, 448, 512)
MAX_INPUT_LENGTH = 512


@dataclass
class SettingStats:
    """Running totals for one retrieval setting."""

    name: str
    questions: int = 0
    strict_hits: int = 0
    gold_tables: int = 0
    gold_hits: int = 0
    kept_tables: int = 0
    full_tables: int = 0
    input_lengths: list[int] = field(default_factory=list)

    def add(self, gold: set[str], kept: Sequence[str], num_tables: int, input_length: int) -> None:
        kept_set = set(kept)
        self.questions += 1
        self.strict_hits += gold <= kept_set
        self.gold_tables += len(gold)
        self.gold_hits += len(gold & kept_set)
        self.kept_tables += len(kept_set)
        self.full_tables += num_tables
        self.input_lengths.append(input_length)

    def row(self) -> str:
        lengths = np.asarray(self.input_lengths)
        return (
            f"{self.name:<12} {100 * self.strict_hits / self.questions:>8.1f} "
            f"{100 * self.gold_hits / max(self.gold_tables, 1):>8.1f} "
            f"{self.kept_tables / self.questions:>6.2f} / {self.full_tables / self.questions:<5.2f} "
            f"{100 * float((lengths > MAX_INPUT_LENGTH).mean()):>7.1f} "
            f"{float(np.percentile(lengths, 95)):>8.0f}"
        )


HEADER = (
    f"{'setting':<12} {'strict R':>8} {'table R':>8} {'tables kept/full':>15} "
    f"{'> 512 %':>7} {'p95 tok':>8}"
)


def _input_builder(row):
    """schema text -> the full T5 input for this question (for the adaptive budget)."""
    return lambda schema_text: format_input(
        row["question"], row["db_id"], schema_text, row.get("evidence")
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["spider", "bird"])
    parser.add_argument("--split", required=True, choices=["train", "val", "dev"])
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL, help="sentence-transformers model")
    parser.add_argument("--tokenizer", default="google/flan-t5-base", help="T5 checkpoint for token counts")
    parser.add_argument("--no-fk", action="store_true", help="turn off foreign-key bridge expansion")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N questions")
    args = parser.parse_args(argv)

    from transformers.utils import logging as hf_logging

    from approach2_t5.modeling import load_tokenizer

    # Inputs over 512 tokens are expected here; measuring them is the point.
    hf_logging.set_verbosity_error()
    tokenizer, _ = load_tokenizer(args.tokenizer)

    rows = read_jsonl(paths.jsonl_path(args.dataset, args.split))
    if args.limit is not None:
        rows = rows[: args.limit]
    retriever = TableRetriever(
        paths.tables_json(args.dataset, args.split), SentenceTransformerEmbedder(args.model)
    )
    expand = not args.no_fk

    settings: list[tuple[str, dict]] = [("full schema", {})]
    settings += [(f"top_k={k}", {"top_k": k}) for k in TOP_KS]
    settings += [
        (f"budget={b}", {"token_budget": b, "tokenizer": tokenizer}) for b in TOKEN_BUDGETS
    ]
    settings += [("adaptive 512", {"max_input_tokens": MAX_INPUT_LENGTH, "tokenizer": tokenizer})]
    stats = {name: SettingStats(name) for name, _ in settings}

    started = time.time()
    skipped = 0
    for row in rows:
        schema = retriever.schemas[row["db_id"]]
        try:
            gold = set(extract_links(row["gold_sql"], schema).tables)
        except ValueError:
            skipped += 1
            continue

        scores = retriever.score_tables(row["question"], row["db_id"], row.get("evidence"))
        inputs, kept_per_setting = [], []
        for name, kwargs in settings:
            if name == "full schema":
                kept = [t.name for t in schema.tables]
            else:
                if "max_input_tokens" in kwargs:
                    kwargs = {**kwargs, "build_input": _input_builder(row)}
                kept = retriever.select(
                    row["db_id"], scores, expand_foreign_keys=expand, **kwargs
                ).tables
            schema_text = serialize_schema(schema, subset={t: None for t in kept})
            inputs.append(format_input(row["question"], row["db_id"], schema_text, row.get("evidence")))
            kept_per_setting.append(kept)

        # Full model input, with the EOS token T5 adds.
        lengths = [len(ids) for ids in tokenizer(inputs, add_special_tokens=True)["input_ids"]]
        for (name, _), kept, length in zip(settings, kept_per_setting, lengths):
            stats[name].add(gold, kept, len(schema.tables), length)

    evaluated = len(rows) - skipped
    print(
        f"{args.dataset} {args.split}: {evaluated} questions evaluated, "
        f"{skipped} skipped (gold SQL not parsed)"
    )
    print(
        f"embedder: {args.model} | tokenizer: {args.tokenizer} | "
        f"fk bridges: {'on' if expand else 'off'} | {time.time() - started:.0f}s"
    )
    if not evaluated:
        return
    print()
    print(HEADER)
    print("-" * len(HEADER))
    for name, _ in settings:
        print(stats[name].row())


if __name__ == "__main__":
    main()
