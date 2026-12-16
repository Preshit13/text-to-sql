"""Evaluate the ambiguity check on AmbiQT.

AmbiQT keeps Spider's questions word for word and makes the *schema*
ambiguous, in four ways: column synonyms, table synonyms, a table split in two,
and an extra table of precomputed aggregates. That gives a paired test:

* positives: each AmbiQT question with its ambiguous schema;
* negatives: the same questions (each once) with the original Spider schema.

Both sides use names-only schemas (AmbiQT has no types or keys), so a detector
can't tell them apart by anything but the names.

Reported per ambiguity type and overall: AUC of the score, recall at the
threshold, and on the negatives, the false positive rate. Overall, balanced
accuracy (the mean of recall and 1 - false positive rate) is the headline
number; precision and F1 are shown too, but they depend on AmbiQT's ratio of
about three ambiguous questions per original one. "Right pair" is the share of flagged
positives whose two alternatives are the two readings: one item used only by
the first gold query and one used only by the second.

Schema detector (needs no text-to-SQL model)::

    python -m shared.eval_ambiguity --detector schema

The threshold is tuned on AmbiQT train (best recall minus false positive rate) unless ``--threshold`` is
given, then everything is reported on AmbiQT validation.

Candidate detector, from a JSONL file of SQL candidates (best first), one line
per question: ``{"id": ..., "candidates": [sql, ...]}``. Positives use the
AmbiQT ids from ``data/processed/ambiqt_validation.jsonl``; negatives use the
Spider dev ids from ``data/processed/spider_dev.jsonl``::

    python -m shared.eval_ambiguity --detector candidates --candidates outputs/cands.jsonl

To get candidates on AmbiQT's ambiguous schemas, a model needs them in
tables.json format. ``--write-tables`` writes one entry per AmbiQT validation
question, with the question's id as ``db_id``::

    python -m shared.eval_ambiguity --write-tables outputs/ambiqt_tables.json

Both detectors together (flag when either flags; ``--combine both`` flags only when both do).
The schema detector's threshold is tuned as above; questions without candidates are judged by
the schema detector alone::

    python -m shared.eval_ambiguity --detector combined --candidates outputs/cands.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from approach3_linking.labels import extract_links
from common import paths
from common.io_utils import read_jsonl
from common.schema import Schema, load_schemas
from shared.ambiguity import (
    AmbiguityResult,
    CandidateAmbiguityDetector,
    SchemaAmbiguityDetector,
    combine,
    names_only,
    schema_from_text,
)

KINDS = ("col-synonyms", "tbl-synonyms", "tbl-split", "tbl-agg")


@dataclass
class Example:
    """One question with the schema it is asked on."""

    id: str
    kind: str  # an AmbiQT kind for positives, "original" for negatives
    db_id: str
    question: str
    schema: Schema
    gold_sqls: tuple[str, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return self.kind != "original"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_ambiqt(split: str) -> list[dict]:
    """Raw AmbiQT rows of one split ("train" or "validation"), with ``kind`` and ``id`` added.

    Validation ids match ``common.build_jsonl`` (``ambiqt_<kind>_<i>``).
    """
    rows = []
    for kind in KINDS:
        with open(os.path.join(paths.AMBIQT_DIR, kind, split + ".json"), encoding="utf-8") as f:
            for i, row in enumerate(json.load(f)):
                prefix = "ambiqt" if split == "validation" else "ambiqt_" + split
                rows.append(dict(row, kind=kind, id="%s_%s_%d" % (prefix, kind, i)))
    return rows


def build_examples(rows: Sequence[dict], spider_schemas: dict[str, Schema],
                   negative_ids: dict[tuple[str, str], str] | None = None) -> list[Example]:
    """Positives from AmbiQT rows, plus one negative per distinct (db_id, question)."""
    examples, seen = [], set()
    for row in rows:
        examples.append(Example(
            id=row["id"], kind=row["kind"], db_id=row["db_id"], question=row["question"],
            schema=schema_from_text(row["db_id"], row["schema_without_content"]),
            gold_sqls=(row["query1"], row["query2"]),
        ))
        key = (row["db_id"], row["question"])
        if key in seen:
            continue
        seen.add(key)
        negative_id = (negative_ids or {}).get(key, "original_%d" % len(seen))
        examples.append(Example(
            id=negative_id, kind="original", db_id=row["db_id"], question=row["question"],
            schema=names_only(spider_schemas[row["db_id"]]),
        ))
    return examples


def ambiqt_tables_entries(rows: Sequence[dict]) -> list[dict]:
    """tables.json entries for AmbiQT's ambiguous schemas, one per question, keyed by its id."""
    entries = []
    for row in rows:
        schema = schema_from_text(row["id"], row["schema_without_content"])
        names = [t.name for t in schema.tables]
        columns = [[-1, "*"]] + [[i, c.name] for i, t in enumerate(schema.tables) for c in t.columns]
        entries.append({
            "db_id": row["id"],
            "table_names_original": names,
            "table_names": names,
            "column_names_original": columns,
            "column_names": columns,
            "column_types": ["text"] * len(columns),
            "primary_keys": [],
            "foreign_keys": [],
        })
    return entries


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    if not positive_scores or not negative_scores:
        return float("nan")
    wins = 0.0
    for p in positive_scores:
        for n in negative_scores:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positive_scores) * len(negative_scores))


def best_threshold(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """The score threshold (flag if score >= threshold) with the best recall minus false positive rate.

    This (Youden's J) does not depend on how many positives there are per
    negative. Best F1 would: AmbiQT has about three ambiguous questions per
    original one, so F1 favors flagging nearly everything.
    """
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("tuning needs both ambiguous and original questions")
    best_j, best = -2.0, 1.0
    for threshold in sorted(set(scores)):
        tpr = sum(1 for s, y in zip(scores, labels) if y and s >= threshold) / positives
        fpr = sum(1 for s, y in zip(scores, labels) if not y and s >= threshold) / negatives
        if tpr - fpr > best_j:
            best_j, best = tpr - fpr, threshold
    return best


def readings(example: Example) -> tuple[set[str], set[str]]:
    """Items used only by the first gold query, and only by the second."""
    used = []
    for sql in example.gold_sqls:
        links = extract_links(sql, example.schema)
        used.append({t.lower() for t in links.tables} | {f"{t}.{c}".lower() for t, c in links.columns})
    return used[0] - used[1], used[1] - used[0]


def right_pair(example: Example, result: AmbiguityResult) -> bool:
    """True if the two alternatives are one item from each reading."""
    if result.alternatives is None or None in result.alternatives:
        return False
    try:
        first_only, second_only = readings(example)
    except ValueError:
        return False
    a, b = (x.lower() for x in result.alternatives)
    return (a in first_only and b in second_only) or (a in second_only and b in first_only)


def report(examples: Sequence[Example], results: Sequence[AmbiguityResult], title: str) -> dict:
    """Print the metrics table and return the overall numbers."""
    negatives = [r for e, r in zip(examples, results) if not e.ambiguous]
    negative_scores = [r.score for r in negatives]
    false_positives = sum(r.ambiguous for r in negatives)

    print(title)
    print("  %-14s %6s %7s %8s %11s" % ("type", "n", "AUC", "recall", "right pair"))
    overall = {}
    for kind in KINDS + ("all",):
        pairs = [(e, r) for e, r in zip(examples, results)
                 if e.ambiguous and (kind == "all" or e.kind == kind)]
        if not pairs:
            continue
        flagged = [(e, r) for e, r in pairs if r.ambiguous]
        recall = 100 * len(flagged) / len(pairs)
        right = 100 * sum(right_pair(e, r) for e, r in flagged) / len(flagged) if flagged else 0.0
        area = auc([r.score for _, r in pairs], negative_scores)
        print("  %-14s %6d %7.3f %7.1f%% %10.1f%%" % (kind, len(pairs), area, recall, right))
        if kind == "all":
            tp = len(flagged)
            precision = 100 * tp / (tp + false_positives) if tp + false_positives else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            overall = {"auc": area, "recall": recall, "precision": precision, "f1": f1,
                       "right_pair": right}
    fpr = 100 * false_positives / len(negatives) if negatives else 0.0
    overall["false_positive_rate"] = fpr
    overall["balanced_accuracy"] = (overall["recall"] + 100 - fpr) / 2
    print("  original questions: %d, flagged by mistake %.1f%%" % (len(negatives), fpr))
    print("  balanced accuracy %.1f%% | precision %.1f%%, recall %.1f%%, F1 %.1f (precision and F1 depend"
          " on the ~3:1 ambiguous:original ratio)"
          % (overall["balanced_accuracy"], overall["precision"], overall["recall"], overall["f1"]))
    return overall


def run(detect: Callable[[Example], AmbiguityResult], examples: Sequence[Example]) -> list[AmbiguityResult]:
    return [detect(e) for e in examples]


def tuned_schema_detector(args: argparse.Namespace, spider: dict[str, Schema]) -> SchemaAmbiguityDetector:
    """Schema detector with its threshold tuned on AmbiQT train (or set by ``--threshold``)."""
    from shared.retrieval import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder

    detector = SchemaAmbiguityDetector(SentenceTransformerEmbedder(args.model or DEFAULT_EMBEDDING_MODEL))
    if args.threshold is not None:
        detector.threshold = args.threshold
        return detector
    train = load_ambiqt("train")
    rng = random.Random(42)
    sample = [r for kind in KINDS
              for r in rng.sample([x for x in train if x["kind"] == kind],
                                  min(args.tune_per_type, sum(x["kind"] == kind for x in train)))]
    tune = build_examples(sample, spider)
    scores = [detector.score(e.question, e.schema)[0] for e in tune]
    detector.threshold = best_threshold(scores, [e.ambiguous for e in tune])
    print("tuned on %d AmbiQT train questions: threshold %.3f" % (len(tune), detector.threshold))
    return detector


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the ambiguity check on AmbiQT.")
    parser.add_argument("--detector", choices=["schema", "candidates", "combined"], default="schema")
    parser.add_argument("--threshold", type=float, help="skip tuning and use this threshold")
    parser.add_argument("--tune-per-type", type=int, default=500,
                        help="AmbiQT train questions per type used for tuning (seed 42)")
    parser.add_argument("--limit", type=int, help="only the first N validation questions per type")
    parser.add_argument("--model", default=None, help="schema detector: embedding model")
    parser.add_argument("--candidates", help="candidates detector: JSONL with id and candidates")
    parser.add_argument("--top-n", type=int, default=2, help="candidates detector: candidates compared")
    parser.add_argument("--combine", choices=["either", "both"], default="either",
                        help="combined detector: flag when either detector flags, or only when both do")
    parser.add_argument("--write-tables", metavar="PATH",
                        help="write AmbiQT validation schemas as tables.json and exit")
    args = parser.parse_args(argv)

    validation = load_ambiqt("validation")
    if args.write_tables:
        with open(args.write_tables, "w", encoding="utf-8") as f:
            json.dump(ambiqt_tables_entries(validation), f)
        print("wrote %d schemas to %s" % (len(validation), args.write_tables))
        return

    if args.limit:
        validation = [r for kind in KINDS for r in [x for x in validation if x["kind"] == kind][: args.limit]]
    spider = load_schemas(paths.tables_json("spider", "dev"))
    dev_ids = {(r["db_id"], r["question"]): r["id"] for r in read_jsonl(paths.jsonl_path("spider", "dev"))}
    examples = build_examples(validation, spider, dev_ids)

    if args.detector in ("schema", "combined"):
        detector = tuned_schema_detector(args, spider)
        results = run(lambda e: detector.check(e.question, e.schema), examples)
        if args.detector == "schema":
            report(examples, results, "schema detector on AmbiQT validation (threshold %.3f)" % detector.threshold)
            return
        if not args.candidates:
            parser.error("--detector combined needs --candidates")
        candidates = {r["id"]: r["candidates"] for r in read_jsonl(args.candidates)}
        missing = sum(e.id not in candidates for e in examples)
        if missing:
            print("note: %d questions have no candidates and are judged by the schema detector alone" % missing)
        cand = CandidateAmbiguityDetector(top_n=args.top_n)
        merged = [combine(r, cand.check(e.schema, candidates.get(e.id, [])), detector.threshold, cand.threshold,
                          args.combine) for e, r in zip(examples, results)]
        report(examples, merged, "combined detector (%s) on AmbiQT validation (schema threshold %.3f, top %d)"
               % (args.combine, detector.threshold, args.top_n))
    else:
        if not args.candidates:
            parser.error("--detector candidates needs --candidates")
        candidates = {r["id"]: r["candidates"] for r in read_jsonl(args.candidates)}
        missing = [e.id for e in examples if e.id not in candidates]
        if missing:
            print("warning: %d questions have no candidates and are left out" % len(missing))
        examples = [e for e in examples if e.id in candidates]
        detector = CandidateAmbiguityDetector(top_n=args.top_n)
        results = run(lambda e: detector.check(e.schema, candidates[e.id]), examples)
        report(examples, results, "candidate detector on AmbiQT validation (top %d)" % args.top_n)


if __name__ == "__main__":
    main()
