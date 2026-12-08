"""Loading examples, building prompts and length-based batching for approach 1."""
import hashlib
import random

from common import paths
from common.io_utils import read_jsonl
from approach1_qwen.prompt import build_prompt
from approach1_qwen.schema import get_schema_text


def db_fold(db_id, nfolds=2):
    """Fold of a database, from an md5 hash so it is the same in every run. Needed for the
    cross-fitted DPO candidates."""
    return int(hashlib.md5(db_id.encode()).hexdigest(), 16) % nfolds


def load_examples(names, limit=None, fold=None, in_fold=True, seed=0):
    """names is like "spider_train,bird_train". With fold=k, keep the databases in fold k
    (in_fold=True) or everything except fold k (in_fold=False)."""
    rows = []
    for name in names.split(","):
        dataset, split = name.split("_")
        rows += read_jsonl(paths.jsonl_path(dataset, split))
    if fold is not None:
        rows = [r for r in rows if (db_fold(r["db_id"]) == fold) == in_fold]
    if limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def prompt_for(tok, row):
    # a row can carry its own schema text (schema_text), otherwise the full schema is used
    schema = row.get("schema_text") or get_schema_text(row["dataset"], row["db_id"], row["split"])
    return build_prompt(tok, row["question"], schema, row.get("evidence"))


def token_batches(lengths, max_tokens, max_items, shuffle, seed=0):
    """Sort by length and cut into batches, so similar lengths sit together and less is
    wasted on padding. A batch is capped at max_tokens after padding (longest * count)
    and at max_items examples. Returns lists of example indexes."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur, longest = [], [], 0
    for i in order:
        longest = max(longest, lengths[i])
        if cur and (longest * (len(cur) + 1) > max_tokens or len(cur) >= max_items):
            batches.append(cur)
            cur, longest = [], lengths[i]
        cur.append(i)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches
