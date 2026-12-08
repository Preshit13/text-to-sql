"""Self-correction loop. Works with any TextToSQLModel.

Two strategies:
  reprompt  show the model its failed query and the error and ask for a fix. The model needs a
            repair(question, db_id, failed_sql, error, evidence) method (approach 1 has one).
  fallback  ask for several candidates and take the first one that runs. Works with every model.

A query "fails" if it errors or times out. With empty_is_failure=True an empty result counts
too, but an empty result can be the right answer, so that is off by default.

    from shared.self_correction import self_correct
    sql, attempts = self_correct(model, question, db_id, db_path, evidence)

On a whole predictions file, python -m shared.self_correction applies the fallback strategy
to saved candidates (see the bottom of this file).
"""
from eval.sql_exec import execute_sql

TIMEOUT = 10.0


def check(db_path, sql, empty_is_failure=False):
    """None if the query is fine, otherwise a short message saying what went wrong."""
    rows, err = execute_sql(db_path, sql, timeout=TIMEOUT, max_rows=5)
    if err is not None:
        return "Error: " + err
    if empty_is_failure and len(rows) == 0:
        return "The query ran but returned no rows."
    return None


def first_that_runs(candidates, db_path, empty_is_failure=False):
    """(sql, attempts) for a list of candidates, best first. If none runs, the first one is kept."""
    attempts = []
    for cand in candidates:
        problem = check(db_path, cand, empty_is_failure)
        attempts.append({"sql": cand, "problem": problem})
        if problem is None:
            return cand, attempts
    return candidates[0], attempts


def self_correct(model, question, db_id, db_path, evidence=None, strategy=None,
                 max_attempts=2, num_candidates=5, empty_is_failure=False):
    """Returns (final_sql, attempts). attempts is a list of {"sql", "problem"} dicts, kept for the log.
    strategy defaults to reprompt when the model has repair(), otherwise fallback."""
    if strategy is None:
        strategy = "reprompt" if hasattr(model, "repair") else "fallback"
    sql = model.predict(question, db_id, evidence)[0]
    problem = check(db_path, sql, empty_is_failure)
    attempts = [{"sql": sql, "problem": problem}]
    if problem is None:
        return sql, attempts

    if strategy == "fallback":
        for cand in model.predict(question, db_id, evidence, num_candidates=num_candidates)[1:]:
            p = check(db_path, cand, empty_is_failure)
            attempts.append({"sql": cand, "problem": p})
            if p is None:
                return cand, attempts
        return sql, attempts   # nothing ran, so stick with the first answer

    # reprompt: show the latest failed query and its problem, at most max_attempts times
    for _ in range(max_attempts):
        new_sql = model.repair(question, db_id, attempts[-1]["sql"], problem, evidence)
        problem = check(db_path, new_sql, empty_is_failure)
        attempts.append({"sql": new_sql, "problem": problem})
        if problem is None:
            return new_sql, attempts
    return sql, attempts


if __name__ == "__main__":
    # fallback over a predictions file that has a "candidates" list per question (best first)
    #   python -m shared.self_correction --pred outputs/x.jsonl --dataset spider --split dev --out outputs/x__sc.jsonl
    import argparse

    from common import paths
    from common.io_utils import read_jsonl, write_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--empty_is_failure", action="store_true")
    args = ap.parse_args()
    rows = {r["id"]: r for r in read_jsonl(paths.jsonl_path(args.dataset, args.split))}
    out, failed, fixed = [], 0, 0
    for p in read_jsonl(args.pred):
        r = rows[p["id"]]
        cands = [p["pred_sql"]] + [c for c in p.get("candidates", []) if c != p["pred_sql"]]
        sql, attempts = first_that_runs(cands, paths.db_path(r["dataset"], r["db_id"], r["split"]), args.empty_is_failure)
        failed += attempts[0]["problem"] is not None
        fixed += attempts[0]["problem"] is not None and attempts[-1]["problem"] is None
        out.append({"id": p["id"], "pred_sql": sql, "attempts": attempts})
    write_jsonl(args.out, out)
    print("failed first tries: %d of %d, a later candidate runs for %d" % (failed, len(out), fixed))
