"""Schema-view voting for approach 3.

The linker gives one score per table and column. Cutting the scores at different cutoffs
gives several versions ("views") of the same schema, from tight to the full schema. The
generator writes one greedy query per view. All queries are run, and the answer that most
views agree on wins; a tie goes to the view listed first (the default view).

The control is ordinary self-consistency: the same number of sampled queries on one view,
with the same voting rule.

Ported from Harsh's ``views.py`` (the voting and the command line; his extra analysis is in
``approach3_linking/README.md``). Views as used in the results, in tie-break order:
D default (0.02 / 0.01), L loose (0.002 / 0.001), T tight (0.5 / 0.5), F full schema.

    python -m approach3_linking.views --data spider_dev \
        --view outputs/approach3/a3gen_noise__a3linkB-spider_dev.jsonl \
        --view outputs/approach3/views__a3vL-spider_dev.jsonl \
        --view outputs/approach3/views__a3vT-spider_dev.jsonl \
        --view outputs/approach3/views__full-spider_dev.jsonl \
        --out outputs/approach3/my_vote__spider_dev.jsonl

    # control: vote over the sampled candidates of one view
    python -m approach3_linking.views --data spider_dev --candidates outputs/approach3/views__samp-spider_dev.jsonl

The written file is a normal predictions file, so score it with ``eval.evaluate``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from approach3_linking.classifier import load_split
from common import paths
from common.io_utils import read_jsonl, write_jsonl
from eval.sql_exec import execute_sql, same_result

GOLD_TIMEOUT = 30.0
PRED_TIMEOUT = 10.0

Rows = list  # rows a query returned; None stands for a query that failed


def vote(results: Sequence[Rows | None]) -> tuple[int, int]:
    """Index of the winning query and its number of votes.

    ``results`` holds each query's rows (None if it failed), in tie-break order. A query's
    votes are the number of queries, itself included, that returned the same rows. A failed
    query gets no votes; if every query failed, the first one wins with 0 votes.
    """
    votes = [0 if r is None else sum(o is not None and same_result(r, o) for o in results)
             for r in results]
    best = max(range(len(results)), key=lambda i: (votes[i], -i))
    return best, votes[best]


def first_that_runs(results: Sequence[Rows | None]) -> int:
    """Index of the first query that ran (0 if none did): the fallback rule."""
    return next((i for i, r in enumerate(results) if r is not None), 0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Vote over several predictions per question.")
    parser.add_argument("--data", required=True, help="e.g. spider_dev")
    parser.add_argument("--view", action="append", default=[],
                        help="predictions file (id, pred_sql) of one view; repeat, in tie-break order")
    parser.add_argument("--candidates", help="file with id and candidates (a list of SQL) to vote over")
    parser.add_argument("--out", help="write the voted predictions here")
    args = parser.parse_args(argv)
    if bool(args.view) == bool(args.candidates):
        parser.error("give either --view files or one --candidates file")

    rows, _ = load_split(args.data)
    if args.view:
        views = [{r["id"]: r["pred_sql"] for r in read_jsonl(f)} for f in args.view]
        queries = {r["id"]: [v.get(r["id"], "") for v in views] for r in rows}
    else:
        cands = {r["id"]: r["candidates"] for r in read_jsonl(args.candidates)}
        queries = {r["id"]: cands.get(r["id"], []) or [""] for r in rows}

    out, right, agree = [], 0, {}
    for n, row in enumerate(rows):
        if n % 200 == 0:
            print("running queries %d of %d" % (n, len(rows)), flush=True)
        dataset, split = args.data.split("_", 1)
        db = paths.db_path(dataset, row["db_id"], split)
        gold, _ = execute_sql(db, row["gold_sql"], timeout=GOLD_TIMEOUT)
        cache = {}
        for sql in queries[row["id"]]:
            if sql not in cache:
                rows_out, err = execute_sql(db, sql, timeout=PRED_TIMEOUT)
                cache[sql] = rows_out if err is None else None
        results = [cache[sql] for sql in queries[row["id"]]]
        best, votes = vote(results)
        right += results[best] is not None and gold is not None and same_result(results[best], gold)
        agree[votes] = agree.get(votes, 0) + 1
        out.append({"id": row["id"], "pred_sql": queries[row["id"]][best], "votes": votes})

    print("%s: voted execution accuracy %.2f over %d questions" % (args.data, 100 * right / len(rows), len(rows)))
    print("questions by number of agreeing queries:", dict(sorted(agree.items())))
    if args.out:
        write_jsonl(args.out, out)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
