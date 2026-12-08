"""Approach 3, stage 1: the schema linking classifier.

A cross-encoder (``roberta-base``) reads the question together with one schema item
(a table with its column names, or one column with its type) and predicts whether the
gold SQL uses that item. Running it on every table and column of a database gives one
relevance score per item; ``prune.py`` turns the scores into a smaller schema.

Ported from Harsh's ``linker.py``, which trained the linker used for the reported results
(Modal A10G, 2026-12-05). The method and settings are the same; the port uses the repo's
modules (``common.paths``, ``common.schema``) and this folder's ``labels.extract_links``
for the training labels. Harsh's run used his own label code; on Spider the two give the
same tables for every query and the same columns for about 98.5% of queries.

Train (needs a GPU for the full data; about 40 minutes on an A10G):

    python -m approach3_linking.classifier train --data spider_train,bird_train --out checkpoints/linker

Score every table and column of a split:

    python -m approach3_linking.classifier score --ckpt checkpoints/linker --data spider_dev \
        --out outputs/approach3/link_spider_dev.jsonl

The score file has one line per question: ``{"id": ..., "scores": {"singer": 0.98, "singer.name": 0.91, ...}}``.
Keys are lowercase: ``table`` for a table and ``table.column`` for a column.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from approach3_linking.labels import extract_links
from common import paths
from common.io_utils import read_jsonl, write_jsonl
from common.schema import Schema, load_schemas

ENCODER = "FacebookAI/roberta-base"
MAX_LENGTH = 256
MAX_COLUMNS_IN_TABLE_TEXT = 25  # keeps the text for a wide table short


def load_split(name: str) -> tuple[list[dict], dict[str, Schema]]:
    """Rows and schemas of a split given as ``<dataset>_<split>``, e.g. ``spider_dev``."""
    dataset, split = name.split("_", 1)
    rows = read_jsonl(paths.jsonl_path(dataset, split))
    return rows, load_schemas(paths.tables_json(dataset, split))


def query_text(question: str, evidence: str | None = None) -> str:
    """The question side of the pair. BIRD's evidence is added as a hint."""
    return question + (" Hint: " + evidence if evidence else "")


def item_key(table: str, column: str | None = None) -> str:
    """Key of a schema item in the score dict: ``table`` or ``table.column``, lowercase."""
    return table.lower() if column is None else f"{table.lower()}.{column.lower()}"


def schema_items(schema: Schema) -> list[tuple[str, str]]:
    """Every table, then every column, as ``(key, text the encoder reads)`` pairs."""
    items = []
    for table in schema.tables:
        names = ", ".join(c.name for c in table.columns[:MAX_COLUMNS_IN_TABLE_TEXT])
        items.append((item_key(table.name), f"table {table.name} with columns {names}"))
    for table in schema.tables:
        for column in table.columns:
            items.append((item_key(table.name, column.name),
                          f"column {column.name} of table {table.name}, type {column.type}"))
    return items


def gold_keys(sql: str, schema: Schema) -> set[str]:
    """Keys of the tables and columns the gold SQL uses."""
    links = extract_links(sql, schema)
    return {item_key(t) for t in links.tables} | {item_key(t, c) for t, c in links.columns}


def training_pairs(rows: list[dict], schemas: dict[str, Schema], negatives: int,
                   rng: random.Random) -> list[tuple[str, str, int]]:
    """``(question text, item text, label)`` pairs for training.

    Per question: every table (used or not), every used column, and ``negatives`` unused
    columns. Half of the unused columns come from used tables (hard negatives, they look
    relevant) and half from other tables. Questions whose gold SQL can't be parsed are skipped.
    """
    pairs = []
    for row in rows:
        schema = schemas[row["db_id"]]
        try:
            used = gold_keys(row["gold_sql"], schema)
        except ValueError:
            continue
        used_tables = {k for k in used if "." not in k}
        question = query_text(row["question"], row.get("evidence"))
        hard, easy = [], []
        for key, text in schema_items(schema):
            if "." not in key or key in used:
                pairs.append((question, text, int(key in used)))
            elif key.split(".")[0] in used_tables:
                hard.append((question, text, 0))
            else:
                easy.append((question, text, 0))
        pairs += rng.sample(hard, min(len(hard), negatives // 2))
        pairs += rng.sample(easy, min(len(easy), negatives - negatives // 2))
    return pairs


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _encode(tokenizer, pairs):
    return tokenizer([q for q, _ in pairs], [s for _, s in pairs], truncation=True,
                     max_length=MAX_LENGTH, padding=True, return_tensors="pt")


def train(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    rows, schemas = [], {}
    for name in args.data.split(","):
        r, s = load_split(name)
        rows += r[:args.limit] if args.limit else r
        schemas.update(s)
    pairs = training_pairs(rows, schemas, args.negatives, rng)
    positive = sum(y for _, _, y in pairs)
    print("questions %d, training pairs %d, positive %.1f%%" % (len(rows), len(pairs), 100 * positive / len(pairs)))

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModelForSequenceClassification.from_pretrained(args.encoder, num_labels=2).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = (len(pairs) // args.batch + 1) * args.epochs
    # 500 warmup steps, then linear decay to 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 500) * max(0.0, 1 - s / total))
    # positives are the rarer class, so they weigh more in the loss
    weight = torch.tensor([1.0, args.pos_weight], device=device)
    step, start = 0, time.time()
    for epoch in range(args.epochs):
        rng.shuffle(pairs)
        running = 0.0
        for b in range(0, len(pairs), args.batch):
            chunk = pairs[b:b + args.batch]
            enc = _encode(tokenizer, [(q, s) for q, s, _ in chunk]).to(device)
            labels = torch.tensor([y for _, _, y in chunk], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running += loss.item()
            if step % 500 == 0:
                print("epoch %d step %d/%d loss %.4f (%.0f min)" % (
                    epoch + 1, step, total, running / 500, (time.time() - start) / 60), flush=True)
                running = 0.0
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    info = {k: v for k, v in vars(args).items() if k != "func"}
    info.update(questions=len(rows), pairs=len(pairs), steps=step,
                train_minutes=round((time.time() - start) / 60, 1))
    with open(os.path.join(args.out, "train_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("saved", args.out)


def load_classifier(ckpt: str):
    """Tokenizer and model from a checkpoint folder written by ``train``."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    return tokenizer, model.to(_device()).eval()


def score_rows(model, tokenizer, rows: list[dict], schemas: dict[str, Schema],
               batch: int = 512) -> list[dict[str, float]]:
    """For each row, a dict from item key to the probability that the item is used."""
    import torch

    pairs, owner = [], []
    for i, row in enumerate(rows):
        question = query_text(row["question"], row.get("evidence"))
        for key, text in schema_items(schemas[row["db_id"]]):
            pairs.append((question, text))
            owner.append((i, key))
    out: list[dict[str, float]] = [{} for _ in rows]
    # similar lengths in one batch means less padding
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        enc = _encode(tokenizer, [pairs[i] for i in idx]).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            probs = torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
        for i, p in zip(idx, probs):
            out[owner[i][0]][owner[i][1]] = round(p, 4)
    return out


def score(args: argparse.Namespace) -> None:
    tokenizer, model = load_classifier(args.ckpt)
    rows, schemas = load_split(args.data)
    scores = score_rows(model, tokenizer, rows, schemas)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, [{"id": r["id"], "scores": s} for r, s in zip(rows, scores)])
    print("wrote", args.out, len(rows))


def config_defaults(config: dict) -> dict:
    """``train`` options taken from a config's ``classifier:`` section and ``train_data``."""
    c = config.get("classifier") or {}
    names = {"checkpoint": "out", "encoder": "encoder", "epochs": "epochs", "learning_rate": "lr",
             "batch_size": "batch", "negatives": "negatives", "pos_weight": "pos_weight"}
    out = {arg: c[key] for key, arg in names.items() if key in c}
    if "train_data" in config:
        out["data"] = ",".join(config["train_data"])
    if "seed" in config:
        out["seed"] = config["seed"]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", help="experiment YAML; its classifier: section sets the defaults below")
    t.add_argument("--encoder", default=ENCODER)
    t.add_argument("--data", default="spider_train,bird_train")
    t.add_argument("--out", help="checkpoint folder, e.g. checkpoints/linker")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--negatives", type=int, default=12, help="unused columns sampled per question")
    t.add_argument("--pos_weight", type=float, default=2.0)
    t.add_argument("--limit", type=int, default=None, help="only the first N questions of each split")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=train)
    s = sub.add_parser("score")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--data", required=True, help="e.g. spider_dev")
    s.add_argument("--out", required=True)
    s.set_defaults(func=score)
    args = parser.parse_args(argv)
    if getattr(args, "config", None):
        import yaml

        with open(args.config, encoding="utf-8") as f:
            t.set_defaults(**config_defaults(yaml.safe_load(f)))
        args = parser.parse_args(argv)   # parse again so command-line options win over the config
    if args.func is train and not args.out:
        parser.error("train needs --out or a config with classifier.checkpoint")
    args.func(args)


if __name__ == "__main__":
    main()
