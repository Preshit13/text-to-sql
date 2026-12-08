"""Approach 3, step 4: turn linking scores into a smaller schema.

Rule (from Harsh's ``subset.py``, the rule used for the reported results):

- A table is kept if its own score is at least ``tau_t``, or if one of its columns scores
  at least 0.5. The best-scoring table is always kept.
- Bridge tables: a table with foreign keys to two kept tables is kept too. Questions rarely
  mention it, so the classifier scores it low, but the query needs it to join the other two.
- Inside a kept table, columns scoring at least ``tau_c`` are kept, plus the key columns
  (its primary key and its foreign keys to other kept tables), so joins stay possible.

The result is a ``{table: [columns]}`` dict for ``common.schema.serialize_schema(subset=...)``.
Cutoffs were picked on val and favor recall (default table 0.02, column 0.01).

Linking quality of a score file written by ``classifier.py``:

    python -m approach3_linking.prune --scores outputs/approach3/link_spider_dev.jsonl --data spider_dev
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping

from approach3_linking.classifier import load_split
from approach3_linking.labels import extract_links
from common.io_utils import read_jsonl
from common.schema import Schema

GRID = [(0.5, 0.5), (0.3, 0.2), (0.2, 0.1), (0.1, 0.05), (0.05, 0.02), (0.02, 0.01)]


def pick(scores: Mapping[str, float], schema: Schema, tau_t: float = 0.02, tau_c: float = 0.01,
         min_tables: int = 1, bridge: bool = True) -> dict[str, list[str]]:
    """Kept tables and columns, as ``{table: [column, ...]}`` in schema order and spelling.

    ``scores`` maps lowercase ``table`` and ``table.column`` keys to probabilities;
    a missing key counts as 0. A kept table can come back with an empty column list
    (no key and no column above ``tau_c``); ``serialize_schema`` then shows all its columns.
    """
    def table_score(t):
        return scores.get(t.name.lower(), 0.0)

    def column_score(t, c):
        return scores.get(f"{t.name.lower()}.{c.name.lower()}", 0.0)

    ranked = sorted(schema.tables, key=table_score, reverse=True)
    kept = {t.name for t in ranked[:min_tables]}
    for t in schema.tables:
        if table_score(t) >= tau_t or any(column_score(t, c) >= 0.5 for c in t.columns):
            kept.add(t.name)

    if bridge:
        neighbours: dict[str, set[str]] = {}
        for fk in schema.foreign_keys:
            neighbours.setdefault(fk.from_table, set()).add(fk.to_table)
            neighbours.setdefault(fk.to_table, set()).add(fk.from_table)
        kept |= {t for t, others in neighbours.items() if len(others & kept) >= 2}

    keys: dict[str, set[str]] = {t.name: set(t.primary_key) for t in schema.tables}
    for fk in schema.foreign_keys:
        if fk.from_table in kept and fk.to_table in kept:
            keys[fk.from_table].add(fk.from_column)
            keys[fk.to_table].add(fk.to_column)

    return {
        t.name: [c.name for c in t.columns if column_score(t, c) >= tau_c or c.name in keys[t.name]]
        for t in schema.tables if t.name in kept
    }


def linking_quality(rows: list[dict], schemas: dict[str, Schema], scores: Mapping[str, Mapping[str, float]],
                    tau_t: float, tau_c: float) -> dict[str, float]:
    """Recall and precision of the kept tables and columns against the gold ones, in percent.

    ``all_tables`` / ``all_columns``: share of questions where nothing the gold SQL uses was
    pruned away. Columns are counted as the generator sees them, key columns included.
    Questions whose gold SQL can't be parsed are skipped.
    """
    tp_t = fp_t = fn_t = tp_c = fp_c = fn_c = all_t = all_c = n = 0
    for row in rows:
        schema = schemas[row["db_id"]]
        try:
            gold = extract_links(row["gold_sql"], schema)
        except ValueError:
            continue
        n += 1
        kept = pick(scores[row["id"]], schema, tau_t, tau_c)
        gold_t = {t.lower() for t in gold.tables}
        kept_t = {t.lower() for t in kept}
        gold_c = {(t.lower(), c.lower()) for t, c in gold.columns}
        kept_c = {(t.lower(), c.lower()) for t, cols in kept.items() for c in cols}
        tp_t += len(gold_t & kept_t); fp_t += len(kept_t - gold_t); fn_t += len(gold_t - kept_t)
        tp_c += len(gold_c & kept_c); fp_c += len(kept_c - gold_c); fn_c += len(gold_c - kept_c)
        all_t += gold_t <= kept_t
        all_c += gold_c <= kept_c

    def pct(a, b):
        return 100 * a / max(1, b)

    return dict(table_recall=pct(tp_t, tp_t + fn_t), table_precision=pct(tp_t, tp_t + fp_t),
                column_recall=pct(tp_c, tp_c + fn_c), column_precision=pct(tp_c, tp_c + fp_c),
                all_tables=pct(all_t, n), all_columns=pct(all_c, n))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Linking quality of a score file over a grid of cutoffs.")
    parser.add_argument("--scores", required=True, help="score file written by classifier.py score")
    parser.add_argument("--data", required=True, help="the split it was scored on, e.g. spider_dev")
    args = parser.parse_args(argv)
    rows, schemas = load_split(args.data)
    scores = {r["id"]: r["scores"] for r in read_jsonl(args.scores)}
    for tau_t, tau_c in GRID:
        m = linking_quality(rows, schemas, scores, tau_t, tau_c)
        print("tau_t %.2f tau_c %.2f | table R %.1f P %.1f | column R %.1f P %.1f | "
              "all tables kept %.1f%%, all columns kept %.1f%%" % (
                  tau_t, tau_c, m["table_recall"], m["table_precision"], m["column_recall"],
                  m["column_precision"], m["all_tables"], m["all_columns"]))


if __name__ == "__main__":
    main()
