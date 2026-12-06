"""Convert Spider, BIRD and AmbiQT into one JSONL format.

Fields: id, dataset, db_id, question, evidence (BIRD only), gold_sql, split.
Also holds out a small validation slice from each training set. The slice is whole
databases, so validation questions are on schemas the model never trained on.

Run from the repo root:  python -m common.build_jsonl
"""
import json
import os
import random

from common import paths
from common.io_utils import write_jsonl

SEED = 42
VAL_SIZE = 300  # roughly how many val questions per dataset


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_train_val(rows):
    """Keep moving whole databases into val until it has about VAL_SIZE questions."""
    rng = random.Random(SEED)
    db_ids = sorted(set(r["db_id"] for r in rows))
    rng.shuffle(db_ids)
    val_dbs, n = set(), 0
    for db in db_ids:
        if n >= VAL_SIZE:
            break
        val_dbs.add(db)
        n += sum(1 for r in rows if r["db_id"] == db)
    for r in rows:
        r["split"] = "val" if r["db_id"] in val_dbs else "train"
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]


def spider_rows(files, split):
    rows = []
    for name in files:
        for ex in load(os.path.join(paths.SPIDER_DIR, name)):
            rows.append({
                "id": "spider_%s_%d" % (split, len(rows)),
                "dataset": "spider",
                "db_id": ex["db_id"],
                "question": ex["question"],
                "evidence": None,
                "gold_sql": ex["query"],
                "split": split,
            })
    return rows


def bird_rows(path, split):
    rows = []
    for i, ex in enumerate(load(path)):
        row = {
            "id": "bird_%s_%d" % (split, i),
            "dataset": "bird",
            "db_id": ex["db_id"],
            "question": ex["question"],
            "evidence": ex.get("evidence") or None,
            "gold_sql": ex["SQL"],
            "split": split,
        }
        if "difficulty" in ex:
            row["difficulty"] = ex["difficulty"]
        rows.append(row)
    return rows


def ambiqt_rows():
    """Every AmbiQT question has two valid queries. gold_sql is the first one, gold_sqls has
    both. The databases are modified copies of the Spider ones."""
    rows = []
    for kind in ["col-synonyms", "tbl-synonyms", "tbl-split", "tbl-agg"]:
        for i, ex in enumerate(load(os.path.join(paths.AMBIQT_DIR, kind, "validation.json"))):
            rows.append({
                "id": "ambiqt_%s_%d" % (kind, i),
                "dataset": "ambiqt",
                "db_id": ex["db_id"],
                "question": ex["question"],
                "evidence": None,
                "gold_sql": ex["query1"],
                "split": "validation",
                "gold_sqls": [ex["query1"], ex["query2"]],
                "orig_sql": ex["orig_query"],
                "ambiguity_type": kind,
                "schema": ex["schema_without_content"],
            })
    return rows


def main():
    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)
    out = {}

    train, val = split_train_val(spider_rows(["train_spider.json", "train_others.json"], "train"))
    out["spider_train"], out["spider_val"] = train, val
    out["spider_dev"] = spider_rows(["dev.json"], "dev")
    out["spider_test"] = spider_rows(["test.json"], "test")

    out["bird_dev"] = bird_rows(os.path.join(paths.BIRD_DEV_DIR, "dev.json"), "dev")
    bird_train = os.path.join(paths.BIRD_TRAIN_DIR, "train.json")
    if os.path.exists(bird_train):
        train, val = split_train_val(bird_rows(bird_train, "train"))
        out["bird_train"], out["bird_val"] = train, val
    else:
        print("BIRD train not found, skipping it")

    out["ambiqt_validation"] = ambiqt_rows()

    for name, rows in out.items():
        write_jsonl(os.path.join(paths.PROCESSED_DIR, name + ".jsonl"), rows)
        print("%-20s %6d questions, %3d databases" % (name, len(rows), len(set(r["db_id"] for r in rows))))


if __name__ == "__main__":
    main()
