"""Sanity check for the harness: a predictions file that is just the gold SQL, so it
should score 100 percent.   python -m eval.make_gold_predictions spider dev out.jsonl"""
import sys

from common import paths
from common.io_utils import read_jsonl, write_jsonl

dataset, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = read_jsonl(paths.jsonl_path(dataset, split))
write_jsonl(out, [{"id": r["id"], "pred_sql": r["gold_sql"]} for r in rows])
print("wrote", len(rows), "predictions to", out)
