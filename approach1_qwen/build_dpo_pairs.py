"""Make (preferred, rejected) SQL pairs for DPO out of the sampled candidates.

Every candidate is executed and labeled:
  correct  same rows as the gold query
  wrong    runs but the rows are different
  error    doesn't run (syntax error, unknown column, timeout)
Only questions with at least one correct and one incorrect candidate give pairs. When all
candidates are right or all are wrong there is nothing to contrast, so those are skipped.

  python -m approach1_qwen.build_dpo_pairs --cands cands_fold0,cands_fold1 --out pairs_all
  python -m approach1_qwen.build_dpo_pairs --cands cands_fold0,cands_fold1 --out pairs_wrong --neg_type wrong
"""
import argparse
import collections
import os
import random
from multiprocessing import Pool

from common import paths
from common.io_utils import read_jsonl, write_jsonl
from eval.sql_exec import execute_sql, same_result

PRED_DIR = os.path.join(paths.REPO_DIR, "outputs", "approach1")   # same folder as modeling.OUT_DIR, without importing torch here
TIMEOUT = 5.0


def label_question(job):
    """Label each distinct candidate of one question. Gives (qid, None) if the gold query itself fails."""
    qid, db, gold_sql, cands = job
    gold_rows, gold_err = execute_sql(db, gold_sql, timeout=30.0)
    if gold_err is not None:
        return qid, None
    labels = {}
    for sql in cands:
        rows, err = execute_sql(db, sql, timeout=TIMEOUT)
        if err is not None:
            labels[sql] = "error"
        else:
            labels[sql] = "correct" if same_result(rows, gold_rows) else "wrong"
    return qid, labels


def load_data():
    data = {}
    for name in ["spider_train", "bird_train", "spider_val", "bird_val"]:
        if os.path.exists(paths.jsonl_path(*name.split("_"))):
            data.update({r["id"]: r for r in read_jsonl(paths.jsonl_path(*name.split("_")))})
    return data


def label_candidates(cand_rows, workers=6):
    """Returns [(data row, Counter of candidate -> times sampled, labels dict), ...]"""
    data = load_data()
    jobs, kept = [], {}
    for c in cand_rows:
        r = data[c["id"]]
        counts = collections.Counter(s for s in c["candidates"] if s)
        jobs.append((r["id"], paths.db_path(r["dataset"], r["db_id"], r["split"]), r["gold_sql"], list(counts)))
        kept[r["id"]] = (r, counts)
    out = []
    with Pool(workers) as pool:
        for n, (qid, lab) in enumerate(pool.imap_unordered(label_question, jobs, chunksize=4)):
            if lab is not None:
                out.append((kept[qid][0], kept[qid][1], lab))
            if (n + 1) % 1000 == 0:
                print("labeled %d of %d questions" % (n + 1, len(jobs)), flush=True)
    return out


def make_pairs(labeled, neg_type="any", pairs_per_question=2, seed=0):
    rng = random.Random(seed)
    pairs = []
    for r, counts, lab in labeled:
        good = [s for s in counts if lab[s] == "correct"]
        bad = [s for s in counts if lab[s] != "correct" and (neg_type == "any" or lab[s] == neg_type)]
        if not good or not bad:
            continue
        # preferred = the correct query the model sampled most often
        chosen = max(good, key=lambda s: counts[s])
        rng.shuffle(bad)
        for rejected in bad[:pairs_per_question]:
            pairs.append({"id": r["id"], "chosen": chosen, "rejected": rejected, "neg_type": lab[rejected]})
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True, help="candidate files in outputs/approach1/, comma separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--neg_type", default="any", choices=["any", "wrong", "error"])
    ap.add_argument("--pairs_per_question", type=int, default=2)
    ap.add_argument("--max_pairs", type=int, default=None)
    ap.add_argument("--labels", default="labels_cands", help="file in outputs/approach1/ where the labels are cached")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    # executing every candidate is slow, so the labels are cached in a file and reused
    label_file = os.path.join(PRED_DIR, args.labels + ".jsonl")
    if os.path.exists(label_file):
        data = load_data()
        labeled = [(data[x["id"]], collections.Counter(x["counts"]), x["labels"]) for x in read_jsonl(label_file)]
    else:
        cand_rows = []
        for name in args.cands.split(","):
            cand_rows += read_jsonl(os.path.join(PRED_DIR, name + ".jsonl"))
        labeled = label_candidates(cand_rows, args.workers)
        write_jsonl(label_file, [{"id": r["id"], "counts": dict(c), "labels": lab} for r, c, lab in labeled])

    n = len(labeled)
    all_right = sum(1 for _, c, lab in labeled if all(lab[s] == "correct" for s in c))
    all_wrong = sum(1 for _, c, lab in labeled if all(lab[s] != "correct" for s in c))
    total = collections.Counter()
    for _, counts, lab in labeled:
        for s, k in counts.items():
            total[lab[s]] += k
    print("questions: %d   all candidates right: %d   all wrong: %d   mixed: %d" % (n, all_right, all_wrong, n - all_right - all_wrong))
    print("candidates:", dict(total))

    pairs = make_pairs(labeled, args.neg_type, args.pairs_per_question)
    if args.max_pairs and len(pairs) > args.max_pairs:
        random.Random(0).shuffle(pairs)
        pairs = pairs[:args.max_pairs]
    write_jsonl(os.path.join(PRED_DIR, args.out + ".jsonl"), pairs)
    print("pairs: %d from %d questions" % (len(pairs), len(set(p["id"] for p in pairs))),
          dict(collections.Counter(p["neg_type"] for p in pairs)))
