"""Self-correction for approach 1 over a whole predictions file.

Same idea as shared/self_correction.py (reprompt strategy), just batched so it is fast
on a GPU. Collect the failed queries, ask the model to fix them all in one go, check
again, and repeat up to max_attempts times.

  python -m approach1_qwen.self_correct_run --data spider_dev --adapters sft_all \
         --pred sft_all__spider_dev --out sft_all__spider_dev__sc
"""
import argparse
import os

from common import paths
from common.io_utils import read_jsonl, write_jsonl
from approach1_qwen.data import load_examples
from approach1_qwen.generate import generate_sql
from approach1_qwen.modeling import OUT_DIR, load_model, load_tokenizer
from approach1_qwen.prompt import build_correction_prompt
from approach1_qwen.schema import get_schema_text
from shared.self_correction import check

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--adapters", default="")
ap.add_argument("--pred", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max_attempts", type=int, default=2)
ap.add_argument("--empty_is_failure", action="store_true")
args = ap.parse_args()

pred_dir = OUT_DIR
rows = load_examples(args.data)
preds = {r["id"]: r["pred_sql"] for r in read_jsonl(os.path.join(pred_dir, args.pred + ".jsonl"))}
tok = load_tokenizer()
model = load_model([a for a in args.adapters.split(",") if a]).eval()


def problem_of(r, sql):
    return check(paths.db_path(r["dataset"], r["db_id"], r["split"]), sql, args.empty_is_failure)


# final starts as the original predictions and only changes when a fix actually runs
final = dict(preds)
attempts = {r["id"]: [{"sql": preds[r["id"]], "problem": problem_of(r, preds[r["id"]])}] for r in rows}
todo = [r for r in rows if attempts[r["id"]][0]["problem"] is not None]
print("failed first tries: %d of %d" % (len(todo), len(rows)))

for attempt in range(args.max_attempts):
    if not todo:
        break
    prompts = []
    for r in todo:
        last = attempts[r["id"]][-1]   # the model sees its latest failed query and the problem
        schema = get_schema_text(r["dataset"], r["db_id"], r["split"])
        prompts.append(build_correction_prompt(tok, r["question"], schema, r.get("evidence"), last["sql"], last["problem"]))
    new_sqls = generate_sql(model, tok, prompts)
    still = []
    for r, s in zip(todo, new_sqls):
        p = problem_of(r, s[0])
        attempts[r["id"]].append({"sql": s[0], "problem": p})
        if p is None:
            final[r["id"]] = s[0]
        else:
            still.append(r)
    print("attempt %d: fixed %d, still failing %d" % (attempt + 1, len(todo) - len(still), len(still)))
    todo = still

write_jsonl(os.path.join(pred_dir, args.out + ".jsonl"),
            [{"id": r["id"], "pred_sql": final[r["id"]], "attempts": attempts[r["id"]]} for r in rows])
print("wrote", args.out)
