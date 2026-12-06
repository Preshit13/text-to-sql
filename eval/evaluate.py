"""Evaluation harness, shared by all three approaches.

Predictions file: JSONL, one line per question, {"id": ..., "pred_sql": ...}
with the ids from the shared data files.

Metrics
  execution_accuracy      predicted query returns the same rows as the gold query
  execution_success_rate  predicted query runs without an error
  exact_match (Spider)    from the official Spider script
  Spider also gets the official script's execution accuracy.

Results go to results/results.csv as one row per metric:
  approach,dataset,setting,metric,value,date,notes

Run from the repo root:
  python -m eval.evaluate --pred preds.jsonl --dataset spider --approach qwen --setting sft_selfcorrect_off

To score a model object directly (anything with the TextToSQLModel interface):
  from eval.evaluate import evaluate_model
  evaluate_model(model, "spider", approach="t5", setting="base")
"""
import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool

from common import paths
from common.io_utils import read_jsonl, write_jsonl
from eval.sql_exec import execute_sql, same_result

EVAL_TIMEOUT = 30.0  # seconds per query, same as the BIRD script


def score_one(job):
    # pred and gold for one question. the job is a tuple so Pool.map can pass it
    db, pred_sql, gold_sql = job
    pred_rows, pred_err = execute_sql(db, pred_sql, timeout=EVAL_TIMEOUT)
    if pred_err is not None:
        return {"ran": False, "correct": False, "error": pred_err}
    gold_rows, gold_err = execute_sql(db, gold_sql, timeout=EVAL_TIMEOUT)
    if gold_err is not None:
        return {"ran": True, "correct": False, "error": "gold query failed: " + gold_err}
    return {"ran": True, "correct": same_result(pred_rows, gold_rows), "error": None}


def clean_sql(sql):
    """Squash to one line and drop the trailing semicolon. An empty prediction turns into
    plain SELECT, which fails, so it gets counted as wrong."""
    sql = " ".join((sql or "").split()).rstrip(";").strip()
    return sql if sql else "SELECT"


def spider_official(examples, preds, split):
    """Run the official Spider script as a subprocess and pull the scores out of what it prints."""
    gold_name = "test_gold.sql" if split == "test" else "dev_gold.sql"
    db_dir = "test_database" if split == "test" else "database"
    with tempfile.TemporaryDirectory() as tmp:
        gold_file = os.path.join(tmp, "gold.sql")
        pred_file = os.path.join(tmp, "pred.sql")
        with open(gold_file, "w", encoding="utf-8") as g, open(pred_file, "w", encoding="utf-8") as p:
            for ex in examples:
                g.write("%s\t%s\n" % (" ".join(ex["gold_sql"].split()), ex["db_id"]))
                p.write(clean_sql(preds[ex["id"]]) + "\n")
        cmd = [sys.executable, "evaluation.py", "--gold", gold_file, "--pred", pred_file,
               "--db", os.path.join(paths.SPIDER_DIR, db_dir),
               "--table", paths.tables_json("spider", split), "--etype", "all"]
        out = subprocess.run(cmd, cwd=paths.SPIDER_EVAL_DIR, capture_output=True, text=True)
    # one row per metric, one number per difficulty level, and the last number is "all"
    result = {}
    for name, key in [("execution", "spider_official_execution_accuracy"), ("exact match", "exact_match")]:
        m = re.search(r"^%s\s+(.*)$" % name, out.stdout, flags=re.M)
        if m:
            result[key] = 100 * float(m.group(1).split()[-1])
    if not result:
        print("official Spider script gave no scores:\n", out.stdout[-2000:], out.stderr[-2000:])
    return result


def evaluate(predictions_file, dataset, split="dev", approach="unknown", setting="default",
             save=True, workers=4, notes=""):
    """Score one predictions file, print the metrics and (when save is on) append them to results.csv."""
    examples = read_jsonl(paths.jsonl_path(dataset, split))
    preds = {r["id"]: r.get("pred_sql", "") for r in read_jsonl(predictions_file)}
    missing = [ex["id"] for ex in examples if ex["id"] not in preds]
    if missing:
        print("warning: %d questions have no prediction, counted as wrong" % len(missing))
        for i in missing:
            preds[i] = ""

    jobs = [(paths.db_path(dataset, ex["db_id"], split), clean_sql(preds[ex["id"]]), ex["gold_sql"])
            for ex in examples]
    with Pool(workers) as pool:
        scores = pool.map(score_one, jobs, chunksize=8)

    n = len(examples)
    metrics = {
        "execution_accuracy": 100 * sum(s["correct"] for s in scores) / n,
        "execution_success_rate": 100 * sum(s["ran"] for s in scores) / n,
    }
    if dataset == "spider":
        metrics.update(spider_official(examples, preds, split))

    print("%s %s (%d questions) | %s | %s" % (dataset, split, n, approach, setting))
    for k, v in metrics.items():
        print("  %-36s %6.2f" % (k, v))

    if save:
        new_file = not os.path.exists(paths.RESULTS_CSV)
        os.makedirs(os.path.dirname(paths.RESULTS_CSV), exist_ok=True)
        today = datetime.date.today().isoformat()
        with open(paths.RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["approach", "dataset", "setting", "metric", "value", "date", "notes"])
            for k, v in metrics.items():
                w.writerow([approach, dataset + "_" + split, setting, k, "%.2f" % v, today, notes])

    per_question = [dict(id=ex["id"], **s) for ex, s in zip(examples, scores)]
    return metrics, per_question


def evaluate_model(model, dataset, split="dev", approach="unknown", setting="default",
                   save=True, pred_file=None, notes=""):
    """Run model.predict() on every question of a split, write the predictions file, then score it."""
    examples = read_jsonl(paths.jsonl_path(dataset, split))
    preds = []
    for ex in examples:
        sqls = model.predict(ex["question"], ex["db_id"], evidence=ex.get("evidence"), num_candidates=1)
        preds.append({"id": ex["id"], "pred_sql": sqls[0] if sqls else ""})
    pred_file = pred_file or os.path.join(paths.REPO_DIR, "outputs", "%s_%s_%s_%s.jsonl" % (approach, setting, dataset, split))
    os.makedirs(os.path.dirname(pred_file), exist_ok=True)
    write_jsonl(pred_file, preds)
    return evaluate(pred_file, dataset, split, approach, setting, save=save, notes=notes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--dataset", required=True, choices=["spider", "bird"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--approach", default="unknown")
    ap.add_argument("--setting", default="default")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no_save", action="store_true", help="only print, don't touch results.csv")
    a = ap.parse_args()
    evaluate(a.pred, a.dataset, a.split, a.approach, a.setting, save=not a.no_save, notes=a.notes)
