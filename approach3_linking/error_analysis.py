"""Error analysis for approach 3: compare settings question by question.

``approach2_t5/error_analysis.py`` explains why predicted queries fail to *run*. Most wrong
answers do run and return the wrong rows, so this script instead runs every setting on the
same questions and asks:

1. How does each setting do by Spider difficulty?
2. Linking or generator? With gold links (oracle) vs. the linked schema: questions only the
   oracle gets right are errors caused by linking; questions both get wrong are generator errors.
3. Does linking help or hurt compared with the full schema, question by question?
4. What does voting over schema views fix, and what does it break?
5. How do the wrong answers of the linked setting split into "crashes" and "runs, wrong rows"?

Run from the repo root (uses the prediction files in outputs/approach3/ by default):

    python -m approach3_linking.error_analysis --data spider_dev
    python -m approach3_linking.error_analysis --data spider_dev --examples 5
"""

from __future__ import annotations

import argparse
import collections
import os
from collections.abc import Mapping, Sequence

from approach2_t5.error_analysis import error_type, spider_hardness
from approach3_linking.classifier import load_split
from common import paths
from common.io_utils import read_jsonl
from eval.evaluate import EVAL_TIMEOUT, clean_sql
from eval.sql_exec import execute_sql, same_result

FOLDER = os.path.join(paths.REPO_DIR, "outputs", "approach3")

# setting name -> prediction file name pattern ({d} is the split, e.g. spider_dev)
SETTINGS = {
    "full": "a3gen_full__{d}.jsonl",
    "linked": "a3gen_noise__a3linkB-{d}.jsonl",
    "fallback": "a3__{d}__sc.jsonl",
    "oracle": "a3gen_noise__a3oracle-{d}.jsonl",
    "views": "views_vote__{d}.jsonl",
    "7b": "ref7b__{d}.jsonl",
}


def outcome(pred_rows, error: str | None, gold_rows) -> str:
    """``right``, ``wrong`` (ran, wrong rows) or ``error`` (did not run)."""
    if error is not None:
        return "error"
    return "right" if gold_rows is not None and same_result(pred_rows, gold_rows) else "wrong"


def transitions(a: Mapping[str, bool], b: Mapping[str, bool]) -> dict[str, int]:
    """How many questions both / only a / only b / neither got right."""
    counts = collections.Counter()
    for qid in a:
        counts[("both" if b[qid] else "only_a") if a[qid] else ("only_b" if b[qid] else "neither")] += 1
    return {k: counts[k] for k in ("both", "only_a", "only_b", "neither")}


def by_group(right: Mapping[str, bool], groups: Mapping[str, str]) -> dict[str, tuple[int, float]]:
    """Accuracy (%) per group: group -> (questions, accuracy)."""
    totals, hits = collections.Counter(), collections.Counter()
    for qid, ok in right.items():
        totals[groups[qid]] += 1
        hits[groups[qid]] += ok
    return {g: (totals[g], 100 * hits[g] / totals[g]) for g in totals}


def run_setting(rows: Sequence[dict], preds: Mapping[str, str], dataset: str, split: str,
                gold: Mapping[str, object]) -> dict[str, tuple[str, str | None]]:
    """Question id -> (outcome, error message or None)."""
    out = {}
    for row in rows:
        db = paths.db_path(dataset, row["db_id"], split)
        rows_out, err = execute_sql(db, clean_sql(preds.get(row["id"], "")), timeout=EVAL_TIMEOUT)
        out[row["id"]] = (outcome(rows_out, err, gold[row["id"]]), err)
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="spider_dev")
    parser.add_argument("--folder", default=FOLDER, help="folder with the prediction files")
    parser.add_argument("--examples", type=int, default=3, help="examples to print per group")
    args = parser.parse_args(argv)
    dataset, split = args.data.split("_", 1)

    rows, _ = load_split(args.data)
    by_id = {r["id"]: r for r in rows}
    gold = {}
    for row in rows:
        g, _ = execute_sql(paths.db_path(dataset, row["db_id"], split), row["gold_sql"], timeout=EVAL_TIMEOUT)
        gold[row["id"]] = g

    results, preds = {}, {}
    for name, pattern in SETTINGS.items():
        path = os.path.join(args.folder, pattern.format(d=args.data))
        if not os.path.exists(path):
            print("skipping %s: %s not found" % (name, path))
            continue
        preds[name] = {p["id"]: p.get("pred_sql") or "" for p in read_jsonl(path)}
        results[name] = run_setting(rows, preds[name], dataset, split, gold)
    right = {name: {q: o == "right" for q, (o, _) in res.items()} for name, res in results.items()}
    n = len(rows)

    print("\n=== Execution accuracy by setting (%d questions)" % n)
    for name in right:
        print("  %-9s %5.1f" % (name, 100 * sum(right[name].values()) / n))

    hardness = spider_hardness(split) if dataset == "spider" else None
    if hardness:
        groups = {r["id"]: h for r, h in zip(rows, hardness)}
        order = ["easy", "medium", "hard", "extra"]
        print("\n=== 1. Accuracy by Spider difficulty")
        print("  %-9s" % "setting" + "".join("%14s" % ("%s (%d)" % (h, list(groups.values()).count(h))) for h in order))
        for name in right:
            acc = by_group(right[name], groups)
            print("  %-9s" % name + "".join("%14.1f" % acc[h][1] for h in order))

    def show(title, ids, settings):
        print("  %s: %d questions" % (title, len(ids)))
        for qid in ids[:args.examples]:
            r = by_id[qid]
            print("    Q:     %s  (%s)" % (r["question"], r["db_id"]))
            for s in settings:
                o, err = results[s][qid]
                print("    %-6s %s   [%s%s]" % (s + ":", preds[s][qid], o, (": " + err[:60]) if err else ""))
            print("    gold:  %s" % r["gold_sql"])

    summary = {}
    if {"oracle", "linked"} <= right.keys():
        t = transitions(right["oracle"], right["linked"])
        summary["oracle_vs_linked"] = t
        print("\n=== 2. Linking or generator? (oracle = gold tables and columns)")
        print("  both right %d | only oracle right (linking error) %d | only linked right %d | "
              "both wrong (generator error) %d" % (t["both"], t["only_a"], t["only_b"], t["neither"]))
        wrong = n - t["both"] - t["only_b"]
        print("  of the %d questions the linked setting gets wrong, %.0f%% are linking errors and %.0f%% "
              "generator errors" % (wrong, 100 * t["only_a"] / wrong, 100 * t["neither"] / wrong))
        show("linking errors", [q for q in right["oracle"] if right["oracle"][q] and not right["linked"][q]],
             ["oracle", "linked"])

    if {"linked", "full"} <= right.keys():
        t = transitions(right["linked"], right["full"])
        summary["linked_vs_full"] = t
        print("\n=== 3. Linked schema vs. full schema")
        print("  both right %d | only linked right %d | only full right %d | both wrong %d (net %+d)" % (
            t["both"], t["only_a"], t["only_b"], t["neither"], t["only_a"] - t["only_b"]))
        show("linking hurt (only full right)", [q for q in right["full"] if right["full"][q] and not right["linked"][q]],
             ["full", "linked"])

    if {"views", "linked"} <= right.keys():
        t = transitions(right["views"], right["linked"])
        summary["views_vs_linked"] = t
        print("\n=== 4. Voting over 4 schema views vs. one view")
        print("  fixed by voting %d | broken by voting %d | both right %d | both wrong %d" % (
            t["only_a"], t["only_b"], t["both"], t["neither"]))
        show("broken by voting", [q for q in right["views"] if right["linked"][q] and not right["views"][q]],
             ["linked", "views"])

    if "linked" in results:
        print("\n=== 5. Wrong answers of the linked setting")
        kinds = collections.Counter(o for o, _ in results["linked"].values() if o != "right")
        errors = collections.Counter(error_type(e) for o, e in results["linked"].values() if o == "error")
        summary["linked_wrong"] = dict(kinds)
        print("  runs but returns wrong rows %d | does not run %d" % (kinds["wrong"], kinds["error"]))
        for kind, c in errors.most_common():
            print("    %-30s %d" % (kind, c))
        if "oracle" in results:
            o_err = collections.Counter(error_type(e) for o, e in results["oracle"].values() if o == "error")
            print("  with gold links the 'no such column' errors go from %d to %d" % (
                errors["no such column"], o_err["no such column"]))

    if {"7b", "views"} <= right.keys():
        t = transitions(right["7b"], right["views"])
        summary["7b_vs_views"] = t
        print("\n=== 6. 7B reference vs. approach 3 with views")
        print("  both right %d | only 7B right %d | only views right %d | both wrong %d" % (
            t["both"], t["only_a"], t["only_b"], t["neither"]))
    return summary


if __name__ == "__main__":
    main()
