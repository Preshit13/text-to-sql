"""Error analysis for a predictions file: why do predicted queries fail to execute?

Run from the repo root::

    python -m approach2_t5.error_analysis \
        --pred outputs/t5_spider_base/predictions/spider_dev.jsonl --dataset spider --split dev \
        --config configs/t5_spider_base.yaml --checkpoint outputs/t5_spider_base/best \
        [--regenerate 10] [--out report.json] \
        [--baseline other_run/predictions/spider_dev.jsonl --label "Run B" --baseline-label "Run A"]

Sections of the report:

0. Outcomes, scored exactly as eval.evaluate does (so EX matches results.csv): correct,
   wrong result (the query ran but returned other rows), and execution errors by type;
   EX and execution success by number of JOINs in the gold query (0 / 1 / 2+), and by
   difficulty (Spider: official hardness; BIRD: the "difficulty" field).
   With --baseline, the same numbers for a second predictions file side by side, plus how
   many questions each run gets right that the other does not.
1. Execution errors, grouped by type (no such column, no such table, syntax error, ...),
   with counts and example question / prediction / gold triples. "no such column"
   errors are split further: the column exists in a different table of the database
   (wrong table or alias), it is a near miss of a real column (e.g. ``create`` for
   ``created``), or it does not exist anywhere in the database.
2. Surface checks that would point to a systematic decoding/tokenization problem:
   odd spacing ("T1 .name", "count (*)"), unbalanced quotes/parentheses/backticks,
   missing "<" or ">" compared to gold, outputs at the max_target_length limit,
   repeated text, and characters in gold SQL or schema text that the tokenizer cannot
   represent (they become <unk>, which skip_special_tokens silently drops).
   Also: predictions that use a table/column name needing quotes (spaces, parentheses,
   dashes, e.g. BIRD's ``Free Meal Count (K-12)``) without backticks, and how many of
   them run, and are correct, once those names are wrapped in backticks.
3. Failure rates by database, by Spider difficulty (from dev.json "sql" and the
   official script's Evaluator.eval_hardness), and by whether the input was truncated
   at max_input_length. If the config enables retrieval, inputs are built with
   retrieval, as the model saw them.
4. With --regenerate N: load the checkpoint once (CPU by default), regenerate N failing
   questions with approach2_t5.model.T5TextToSQL and compare with the saved predictions.

Only the tokenizer is loaded unless --regenerate is given (then the model's tokenizer is
reused, so the model is loaded once).
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import re
import sys
from typing import Any, Mapping, Sequence

from common import paths
from common.io_utils import read_jsonl
from common.schema import load_schemas
from eval.evaluate import clean_sql, score_one

NUM_EXAMPLES = 3

# Error message -> category. The first matching pattern wins.
ERROR_TYPES = [
    ("no such column", re.compile(r"^no such column")),
    ("no such table", re.compile(r"^no such table")),
    ("ambiguous column name", re.compile(r"^ambiguous column name")),
    ("syntax error", re.compile(r"syntax error|incomplete input|unrecognized token")),
    ("misuse of aggregate", re.compile(r"misuse of (aggregate|window)")),
    ("compound SELECT column mismatch", re.compile(r"do not have the same number of result columns")),
    ("no such function", re.compile(r"^no such function")),
    ("wrong number of arguments", re.compile(r"wrong number of arguments")),
    ("timeout", re.compile(r"^timeout")),
]

# Surface patterns that would come from a decoding/spacing bug rather than the model.
SURFACE_PATTERNS = {
    "space before dot (T1 .name)": re.compile(r"\w \.\w"),
    "space after dot (T1. name)": re.compile(r"\b[A-Za-z]\w*\. \w"),
    "space before paren after function (count (*))": re.compile(
        r"\b(count|sum|avg|min|max)\s+\(", re.I),
    "space inside comparison (> =, < =, ! =)": re.compile(r"[<>!] ="),
    "comparison glued to operand (a<b)": re.compile(r"\w[<>]=?\w"),
    "literal <unk> text": re.compile(r"<unk>|�"),
}

_ALIAS = re.compile(r"\b(?:FROM|JOIN)\s+([`\"]?)(\w+)\1(?:\s+AS)?\s+(T\d+)\b", re.I)
_TABLE_REF = re.compile(r"\b(?:FROM|JOIN)\s+([`\"]?)(\w+)\1", re.I)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_rows(pred_file: str, dataset: str, split: str) -> list[dict[str, Any]]:
    """Gold rows joined with predictions, in gold-file order."""
    preds = {p["id"]: p.get("pred_sql") or "" for p in read_jsonl(pred_file)}
    rows = []
    for g in read_jsonl(paths.jsonl_path(dataset, split)):
        if g["id"] not in preds:
            continue
        rows.append({**g, "pred_sql": preds[g["id"]]})
    missing = len(read_jsonl(paths.jsonl_path(dataset, split))) - len(rows)
    if missing:
        print(f"warning: {missing} gold questions have no prediction")
    return rows


def spider_hardness(split: str) -> list[str] | None:
    """Spider difficulty of each question of dev.json (same order as the processed JSONL).

    Uses the "sql" field of dev.json and Evaluator.eval_hardness from the official
    test-suite script. Returns None if either is unavailable.
    """
    if split != "dev":
        return None
    dev_json = os.path.join(paths.SPIDER_DIR, "dev.json")
    if not (os.path.exists(dev_json) and os.path.isdir(paths.SPIDER_EVAL_DIR)):
        return None
    sys.path.insert(0, paths.SPIDER_EVAL_DIR)
    try:
        from evaluation import Evaluator  # type: ignore
    except Exception as e:  # noqa: BLE001 - optional dependency of the report
        print(f"warning: could not import the Spider evaluator ({e}); no difficulty breakdown")
        return None
    finally:
        sys.path.remove(paths.SPIDER_EVAL_DIR)
    with open(dev_json, encoding="utf-8") as f:
        entries = json.load(f)
    evaluator = Evaluator()
    return [evaluator.eval_hardness(e["sql"]) for e in entries]


# ---------------------------------------------------------------------------
# Section 1: execution errors
# ---------------------------------------------------------------------------


def error_type(message: str) -> str:
    for name, pattern in ERROR_TYPES:
        if pattern.search(message):
            return name
    return "other: " + message[:60]


def score_all(jobs: list[tuple[str, str, str]], workers: int = 1) -> list[dict[str, Any]]:
    """eval.evaluate.score_one for each (db, pred_sql, gold_sql), in order."""
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            return pool.map(score_one, jobs, chunksize=8)
    return [score_one(job) for job in jobs]


def execute_all(rows: list[dict[str, Any]], dataset: str, split: str, workers: int = 1) -> None:
    """Score each row as eval.evaluate does and add to it:

    - "error": the prediction's execution error, None if it ran
    - "error_type": the category of "error" (see ERROR_TYPES)
    - "correct": same rows as the gold query
    - "outcome": "correct", "wrong result" (ran, other rows) or "execution error"
    """
    jobs = [(paths.db_path(dataset, r["db_id"], split), clean_sql(r["pred_sql"]), r["gold_sql"])
            for r in rows]
    for r, s in zip(rows, score_all(jobs, workers)):
        r["error"] = None if s["ran"] else s["error"]
        r["error_type"] = error_type(r["error"]) if r["error"] else None
        r["correct"] = bool(s["correct"])
        r["outcome"] = "correct" if r["correct"] else ("wrong result" if s["ran"] else "execution error")


def outcome_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of correct / wrong result / execution error, and of each execution error type."""
    outcomes = collections.Counter(r["outcome"] for r in rows)
    types = collections.Counter(r["error_type"] for r in rows if r["error_type"])
    n = len(rows) or 1
    return {
        "n": len(rows),
        "execution_accuracy": 100 * outcomes["correct"] / n,
        "execution_success_rate": 100 * (len(rows) - outcomes["execution error"]) / n,
        "correct": outcomes["correct"],
        "wrong result": outcomes["wrong result"],
        "execution error": outcomes["execution error"],
        "execution errors by type": dict(types.most_common()),
    }


_LITERAL = re.compile(r"'(?:[^']|'')*'")
_JOIN = re.compile(r"\bJOIN\b", re.I)
JOIN_BUCKETS = ["0 joins", "1 join", "2+ joins"]


def join_bucket(sql: str) -> str:
    """"0 joins", "1 join" or "2+ joins": JOIN keywords in ``sql`` (subqueries included)."""
    n = len(_JOIN.findall(_LITERAL.sub("''", sql)))
    return JOIN_BUCKETS[min(n, 2)]


def ex_table(rows, key, order: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """EX and execution success per group; groups in ``order`` first, the rest sorted."""
    groups: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    rank = {g: i for i, g in enumerate(order or [])}
    table = []
    for g in sorted(groups, key=lambda g: (rank.get(g, len(rank)), str(g))):
        rs = groups[g]
        table.append({
            "group": g,
            "n": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "execution_accuracy": 100 * sum(r["correct"] for r in rs) / len(rs),
            "execution_success_rate": 100 * sum(not r["error"] for r in rs) / len(rs),
        })
    return table


def print_ex_table(title: str, tables: Mapping[str, list[dict[str, Any]]]) -> None:
    """One EX table, or several runs' tables side by side (same groups)."""
    print(f"\n{title}")
    labels = list(tables)
    header = f"  {'group':<14} {'n':>5}" + "".join(f" {lab + ' EX':>14} {lab + ' exec':>14}" for lab in labels)
    print(header)
    groups = [row["group"] for row in next(iter(tables.values()))]
    for g in groups:
        cells = [next((row for row in tables[lab] if row["group"] == g), None) for lab in labels]
        n = next(c["n"] for c in cells if c)
        line = f"  {str(g):<14} {n:>5}"
        for c in cells:
            line += (f" {c['execution_accuracy']:>13.1f}% {c['execution_success_rate']:>13.1f}%" if c
                     else f" {'-':>14} {'-':>14}")
        print(line)


def print_outcomes(counts: Mapping[str, Mapping[str, Any]]) -> None:
    """Outcome counts of one or more runs side by side."""
    labels = list(counts)
    print(f"  {'':<36}" + "".join(f" {lab:>12}" for lab in labels))
    rows = [("EX %", "execution_accuracy", ".2f"), ("execution success %", "execution_success_rate", ".2f"),
            ("correct", "correct", "d"), ("wrong result (ran, other rows)", "wrong result", "d"),
            ("execution error", "execution error", "d")]
    for title, key, fmt in rows:
        print(f"  {title:<36}" + "".join(f" {format(counts[lab][key], fmt):>12}" for lab in labels))
    types = sorted({t for c in counts.values() for t in c["execution errors by type"]},
                   key=lambda t: -max(c["execution errors by type"].get(t, 0) for c in counts.values()))
    for t in types:
        print(f"    {shorten(t, 32):<34}" + "".join(
            f" {counts[lab]['execution errors by type'].get(t, 0):>12}" for lab in labels))


def compare_runs(rows: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Question-level comparison of two scored runs on the same questions (matched by id)."""
    base = {r["id"]: r for r in baseline}
    both = [(r, base[r["id"]]) for r in rows if r["id"] in base]
    return {
        "questions": len(both),
        "both correct": sum(r["correct"] and b["correct"] for r, b in both),
        "only this run correct": sum(r["correct"] and not b["correct"] for r, b in both),
        "only baseline correct": sum(b["correct"] and not r["correct"] for r, b in both),
        "both wrong": sum(not r["correct"] and not b["correct"] for r, b in both),
        "error fixed (baseline failed to execute, this run ran)": sum(
            bool(b["error"]) and not r["error"] for r, b in both),
        "error introduced (baseline ran, this run failed to execute)": sum(
            bool(r["error"]) and not b["error"] for r, b in both),
    }


def column_error_kind(row: Mapping[str, Any], schema) -> str:
    """Why a "no such column" error happened, judged against the schema."""
    match = re.search(r"no such column: (.+)$", row["error"])
    if not match:
        return "unparsed"
    ref = match.group(1).strip()
    alias, _, column = ref.rpartition(".")
    column_l = column.lower().strip('`"')
    tables = {t.name.lower(): {c.name.lower() for c in t.columns} for t in schema.tables}
    all_columns = set().union(*tables.values()) if tables else set()

    if alias:
        aliases = {a.lower(): t.lower() for _, t, a in _ALIAS.findall(row["pred_sql"])}
        table = aliases.get(alias.lower(), alias.lower())
        if table in tables and column_l in tables[table]:
            return "column exists in the referenced table (scope error, e.g. alias used outside its subquery)"
    if column_l in all_columns:
        return "column exists in another table (wrong table/alias)"
    if difflib.get_close_matches(column_l, list(all_columns), n=1, cutoff=0.75):
        return "near miss of a real column (misspelled/altered name)"
    if column_l.startswith(("'", '"')) or not re.fullmatch(r"\w+", column_l):
        return "string literal or expression read as column"
    return "column not in the database (hallucinated)"


def table_error_kind(row: Mapping[str, Any], schema) -> str:
    match = re.search(r"no such table: (.+)$", row["error"])
    name = (match.group(1) if match else "").strip().lower()
    names = [t.name.lower() for t in schema.tables]
    if difflib.get_close_matches(name, names, n=1, cutoff=0.75):
        return "near miss of a real table (e.g. cars for cars_data)"
    return "table not in the database (hallucinated)"


# ---------------------------------------------------------------------------
# Section 2: surface checks
# ---------------------------------------------------------------------------


def unbalanced(sql: str) -> list[str]:
    problems = []
    for q in ("'", '"', "`"):
        if sql.count(q) % 2:
            problems.append(f"odd number of {q}")
    depth = 0
    for ch in re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"", "", sql):
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            break
    if depth != 0:
        problems.append("unbalanced parentheses")
    return problems


def repeated_ngram(tokens: Sequence[str], n: int = 4, times: int = 3) -> bool:
    counts = collections.Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return any(c >= times for c in counts.values())


def surface_checks(rows, tokenizer, max_target_length: int) -> dict[str, dict[str, int]]:
    """Count each surface problem among failed and among executed predictions."""
    checks: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: dict[str, list[str]] = collections.defaultdict(list)

    def hit(name, r):
        checks[name]["failed" if r["error"] else "ok"] += 1
        if r["error"] and len(examples[name]) < NUM_EXAMPLES:
            examples[name].append(r["pred_sql"])

    pred_lengths = None
    if tokenizer is not None:
        pred_lengths = [len(ids) for ids in tokenizer([r["pred_sql"] for r in rows])["input_ids"]]

    for i, r in enumerate(rows):
        pred, gold = r["pred_sql"], r["gold_sql"]
        for name, pattern in SURFACE_PATTERNS.items():
            if pattern.search(pred) and not pattern.search(gold):
                hit(name, r)
        for problem in unbalanced(pred):
            hit(problem, r)
        for op in ("<", ">"):
            if op in gold and op not in pred:
                hit(f'gold has "{op}", prediction does not', r)
        if not pred.strip():
            hit("empty prediction", r)
        if repeated_ngram(pred.split()):
            hit("repeated 4-gram (3+ times)", r)
        if pred_lengths is not None and pred_lengths[i] >= max_target_length:
            hit(f"prediction at max_target_length ({max_target_length} tokens)", r)
        if re.search(r"\b(SELECT|FROM|WHERE|JOIN|AND|OR|ON|=|,|\()\s*$", pred, re.I):
            hit("ends abruptly (keyword/operator at the end)", r)
    return {k: dict(v) for k, v in checks.items()}, dict(examples)


_QUOTED_SPAN = re.compile(r"`[^`]*`|\"[^\"]*\"|'(?:[^']|'')*'|\[[^\]]*\]")
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def names_needing_quotes(schema) -> list[str]:
    """Table and column names of ``schema`` that SQLite only accepts quoted, longest first."""
    names = {t.name for t in schema.tables} | {c.name for t in schema.tables for c in t.columns}
    return sorted((n for n in names if not _PLAIN_NAME.fullmatch(n)), key=lambda n: (-len(n), n))


def _segments(sql: str):
    """``(text, quoted)`` pieces of ``sql``: quoted identifiers and string literals vs the rest."""
    pos = 0
    for m in _QUOTED_SPAN.finditer(sql):
        yield sql[pos : m.start()], False
        yield m.group(0), True
        pos = m.end()
    yield sql[pos:], False


def _names_pattern(names: Sequence[str]) -> re.Pattern | None:
    if not names:
        return None
    # Longest first, so "Enrollment (K-12)" wins over a shorter name it contains.
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w`\"\[])(?:{alternatives})(?![\w`\"\]])", re.I)


def unquoted_names(sql: str, names: Sequence[str]) -> list[str]:
    """Occurrences of ``names`` in ``sql`` outside backticks, double quotes, brackets and literals."""
    pattern = _names_pattern(names)
    if pattern is None:
        return []
    return [m for text, quoted in _segments(sql) if not quoted for m in pattern.findall(text)]


def quote_names(sql: str, names: Sequence[str]) -> str:
    """``sql`` with every unquoted occurrence of ``names`` wrapped in backticks."""
    pattern = _names_pattern(names)
    if pattern is None:
        return sql
    return "".join(text if quoted else pattern.sub(lambda m: f"`{m.group(0)}`", text)
                   for text, quoted in _segments(sql))


def unquoted_name_analysis(rows, schemas, dataset: str, split: str, workers: int = 1) -> dict[str, Any]:
    """Predictions that use a name needing quotes without them, and what quoting would fix.

    Adds "unquoted_names" to the rows where it finds some. Only names that exist in the
    schema are found; a misspelled unquoted name is not.
    """
    names_by_db = {db: names_needing_quotes(s) for db, s in schemas.items()}
    hits = []
    for r in rows:
        found = unquoted_names(r["pred_sql"], names_by_db.get(r["db_id"], []))
        if found:
            r["unquoted_names"] = found
            hits.append(r)
    failed = [r for r in hits if r["error"]]
    jobs = [(paths.db_path(dataset, r["db_id"], split),
             clean_sql(quote_names(r["pred_sql"], names_by_db[r["db_id"]])), r["gold_sql"]) for r in failed]
    fixed = score_all(jobs, workers)
    total_failed = sum(1 for r in rows if r["error"])
    return {
        "predictions with unquoted names": len(hits),
        "of which failed to execute": len(failed),
        "share of all execution failures %": 100 * len(failed) / (total_failed or 1),
        "failed, by error type": dict(collections.Counter(r["error_type"] for r in failed).most_common()),
        "run after adding backticks": sum(s["ran"] for s in fixed),
        "correct after adding backticks": sum(bool(s["correct"]) for s in fixed),
        "EX gain from adding backticks (points)": 100 * sum(bool(s["correct"]) for s in fixed) / (len(rows) or 1),
        "most common names": dict(collections.Counter(
            n for r in failed for n in set(r["unquoted_names"])).most_common(10)),
    }


def tokenizer_roundtrip(tokenizer, texts: Sequence[str]) -> tuple[int, collections.Counter, list[str]]:
    """How many texts do not survive encode -> decode, and which characters are lost."""
    from approach2_t5.modeling import DECODE_KWARGS

    bad, lost, examples = 0, collections.Counter(), []
    encoded = tokenizer(list(texts))["input_ids"]
    for text, ids in zip(texts, encoded):
        back = tokenizer.decode(ids, **DECODE_KWARGS)
        if back.strip() != text.strip():
            bad += 1
            lost.update(set(text) - set(back))
            if tokenizer.unk_token_id in ids:
                lost["<unk present>"] += 1
            if len(examples) < NUM_EXAMPLES:
                examples.append(f"{text!r} -> {back!r}")
    return bad, lost, examples


# ---------------------------------------------------------------------------
# Section 3: clustering
# ---------------------------------------------------------------------------


def rate_table(rows, key) -> list[tuple[str, int, int, float, float]]:
    """(group, n, failed, failure %, share of all failures %) per group, by failures."""
    groups: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    total_failed = sum(1 for r in rows if r["error"]) or 1
    table = []
    for g, rs in groups.items():
        failed = sum(1 for r in rs if r["error"])
        table.append((g, len(rs), failed, 100 * failed / len(rs), 100 * failed / total_failed))
    return sorted(table, key=lambda t: (-t[2], t[0]))


def print_rate_table(title, table, limit=None):
    print(f"\n{title}")
    print(f"  {'group':<34} {'n':>5} {'failed':>7} {'fail %':>7} {'% of fails':>11}")
    for g, n, f, rate, share in table[:limit]:
        print(f"  {str(g):<34} {n:>5} {f:>7} {rate:>6.1f}% {share:>10.1f}%")


# ---------------------------------------------------------------------------
# Section 4: regeneration
# ---------------------------------------------------------------------------


def regenerate(model, rows, n: int) -> list[dict[str, Any]]:
    """Regenerate the first n failing questions; report whether they match the saved SQL."""
    failing = [r for r in rows if r["error"]][:n]
    regenerated = model.predict_batch(failing, num_candidates=1)
    out = []
    for r, cands in zip(failing, regenerated):
        new = cands[0] if cands else ""
        out.append({"id": r["id"], "saved": r["pred_sql"], "regenerated": new,
                    "match": " ".join(new.split()) == " ".join(r["pred_sql"].split())})
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def shorten(text: str, width: int = 220) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pred", required=True, help='predictions JSONL ({"id", "pred_sql"} per line)')
    parser.add_argument("--dataset", default="spider", choices=["spider", "bird"])
    parser.add_argument("--split", default="dev")
    parser.add_argument("--config", help="experiment YAML (for input/target lengths and regeneration)")
    parser.add_argument("--checkpoint", help="checkpoint dir; its tokenizer is used for the length checks")
    parser.add_argument("--regenerate", type=int, default=0, help="regenerate N failing questions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", help="also write the report as JSON")
    parser.add_argument("--baseline", help="a second predictions file on the same split, compared side by side")
    parser.add_argument("--label", default="this run", help="name of --pred in the comparison")
    parser.add_argument("--baseline-label", default="baseline", help="name of --baseline in the comparison")
    parser.add_argument("--workers", type=int, default=4, help="processes for running SQL")
    args = parser.parse_args(argv)

    from approach2_t5.preprocess import (
        RetrievalInputs,
        RetrievalOptions,
        SchemaOptions,
        SchemaTextBuilder,
        format_input,
        load_config,
    )

    config = load_config(args.config) if args.config else {}
    training = config.get("training") or {}
    max_in = int(training.get("max_input_length", 512))
    max_out = int(training.get("max_target_length", 256))

    rows = load_rows(args.pred, args.dataset, args.split)
    schemas = load_schemas(paths.tables_json(args.dataset, args.split))
    report: dict[str, Any] = {"pred": args.pred, "n": len(rows)}

    # Load the model (once) or just the tokenizer.
    model = tokenizer = None
    if args.checkpoint and args.regenerate and config:
        from approach2_t5.model import T5TextToSQL

        model = T5TextToSQL(args.checkpoint, config, dataset=args.dataset, split=args.split,
                            device=args.device, batch_size=4)
        tokenizer = model.tokenizer
    elif args.checkpoint:
        from approach2_t5.modeling import load_tokenizer

        tokenizer, _ = load_tokenizer(args.checkpoint)

    # ---- 0. outcomes, EX by joins and difficulty, comparison with a baseline
    execute_all(rows, args.dataset, args.split, args.workers)
    runs = {args.label: rows}
    if args.baseline:
        baseline_rows = load_rows(args.baseline, args.dataset, args.split)
        execute_all(baseline_rows, args.dataset, args.split, args.workers)
        runs[args.baseline_label] = baseline_rows

    difficulty_order = None
    if args.dataset == "bird":
        difficulty_order = ["simple", "moderate", "challenging"]
        for rs in runs.values():
            for r in rs:
                r["hardness"] = r.get("difficulty") or "unknown"
    else:
        hardness = spider_hardness(args.split)
        gold_ids = [g["id"] for g in read_jsonl(paths.jsonl_path(args.dataset, args.split))]
        if hardness is not None and len(hardness) == len(gold_ids):
            difficulty_order = ["easy", "medium", "hard", "extra"]
            index = dict(zip(gold_ids, hardness))
            for rs in runs.values():
                for r in rs:
                    r["hardness"] = index[r["id"]]

    print("=== 0. Outcomes (scored as eval.evaluate)")
    counts = {label: outcome_counts(rs) for label, rs in runs.items()}
    print_outcomes(counts)
    report["outcomes"] = counts[args.label]
    by_joins = {label: ex_table(rs, lambda r: join_bucket(r["gold_sql"]), JOIN_BUCKETS)
                for label, rs in runs.items()}
    report["by_joins"] = by_joins[args.label]
    print_ex_table("EX by number of JOINs in the gold query", by_joins)
    if difficulty_order:
        by_difficulty = {label: ex_table(rs, lambda r: r["hardness"], difficulty_order)
                         for label, rs in runs.items()}
        report["by_difficulty"] = by_difficulty[args.label]
        print_ex_table("EX by difficulty", by_difficulty)
    if args.baseline:
        comparison = compare_runs(rows, baseline_rows)
        report["baseline"] = {
            "pred": args.baseline, "label": args.baseline_label,
            "outcomes": counts[args.baseline_label],
            "by_joins": by_joins[args.baseline_label],
            "by_difficulty": by_difficulty[args.baseline_label] if difficulty_order else None,
            "comparison": comparison,
        }
        print(f"\n{args.label} vs {args.baseline_label}, question by question")
        for k, v in comparison.items():
            print(f"  {k:<60} {v:>5}")

    # ---- 1. execution errors
    failed = [r for r in rows if r["error"]]
    print(f"\n{len(rows)} predictions, {len(failed)} failed to execute "
          f"({100 * len(failed) / len(rows):.2f}%), execution success {100 - 100 * len(failed) / len(rows):.2f}%")

    by_type = collections.defaultdict(list)
    for r in failed:
        by_type[r["error_type"]].append(r)
    report["error_types"] = {k: len(v) for k, v in sorted(by_type.items(), key=lambda kv: -len(kv[1]))}
    print("\n=== 1. Execution errors by type")
    for name, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"\n[{len(rs)}] {name}")
        for r in rs[:NUM_EXAMPLES]:
            print(f"  Q:    {r['question']}  ({r['db_id']})")
            print(f"  pred: {shorten(r['pred_sql'])}")
            print(f"  gold: {shorten(' '.join(r['gold_sql'].split()))}")
            print(f"  err:  {r['error']}")

    for kind_name, fn, etype in [("no such column", column_error_kind, "no such column"),
                                 ("no such table", table_error_kind, "no such table")]:
        kinds = collections.defaultdict(list)
        for r in by_type.get(etype, []):
            kinds[fn(r, schemas[r["db_id"]])].append(r)
        report[f"{kind_name} breakdown"] = {k: len(v) for k, v in kinds.items()}
        print(f"\n--- '{kind_name}' breakdown")
        for k, rs in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            print(f"  [{len(rs)}] {k}")
            for r in rs[:2]:
                print(f"       {r['error']}  |  {shorten(r['pred_sql'], 160)}")

    # ---- 2. surface checks
    print("\n=== 2. Surface checks (counted only where the gold SQL does not show the same pattern)")
    checks, check_examples = surface_checks(rows, tokenizer, max_out)
    report["surface_checks"] = checks
    if not checks:
        print("  none found")
    for name, c in sorted(checks.items(), key=lambda kv: -kv[1].get("failed", 0)):
        print(f"  {name:<55} failed {c.get('failed', 0):>4}   executed ok {c.get('ok', 0):>4}")
        for ex in check_examples.get(name, []):
            print(f"       e.g. {shorten(ex, 160)}")

    if tokenizer is not None:
        from approach2_t5.preprocess import normalize_sql

        golds = [normalize_sql(r["gold_sql"]) for r in rows]
        bad, lost, ex = tokenizer_roundtrip(tokenizer, golds)
        report["gold_roundtrip_failures"] = bad
        print(f"\n  tokenizer round trip of gold SQL: {bad}/{len(golds)} change "
              f"(lost characters: {dict(lost.most_common(10))})")
        for e in ex:
            print(f"       {shorten(e, 200)}")

    unquoted = unquoted_name_analysis(rows, schemas, args.dataset, args.split, args.workers)
    report["unquoted_names"] = unquoted
    print("\n  names that need quotes (spaces, parentheses, ...) used without backticks:")
    for k, v in unquoted.items():
        print(f"    {k:<42} {v:.2f}" if isinstance(v, float) else f"    {k:<42} {v}")
    for r in [r for r in rows if r.get("unquoted_names") and r["error"]][:NUM_EXAMPLES]:
        print(f"       e.g. {shorten(r['pred_sql'], 160)}")

    # ---- 3. clustering
    print("\n=== 3. Where do failures cluster?")
    db_table = rate_table(rows, lambda r: r["db_id"])
    report["by_db"] = db_table
    print_rate_table("by database (top 15 by failures)", db_table, limit=15)

    if difficulty_order:
        order = {d: i for i, d in enumerate(difficulty_order)}
        hard_table = sorted(rate_table(rows, lambda r: r["hardness"]), key=lambda t: order.get(t[0], 9))
        report["by_hardness"] = hard_table
        print_rate_table("by difficulty", hard_table)

    if tokenizer is not None:
        builder = SchemaTextBuilder(args.dataset, args.split, SchemaOptions.from_config(config))
        if config and RetrievalOptions.from_config(config).enabled:
            # The inputs the model saw: only the tables retrieval kept.
            retrieval = RetrievalInputs(args.dataset, args.split, config, tokenizer)
            texts = retrieval.build(rows)
            print(f"\n  {retrieval.summary()}")
            input_kind = "after retrieval"
        else:
            texts = [format_input(r["question"], r["db_id"], builder(r["db_id"]), r.get("evidence"))
                     for r in rows]
            input_kind = "full schema"
        lengths = [len(ids) for ids in tokenizer(texts)["input_ids"]]
        for r, n in zip(rows, lengths):
            r["input_tokens"] = n
        trunc_table = rate_table(rows, lambda r: f"truncated (> {max_in})" if r["input_tokens"] > max_in
                                 else f"fits (<= {max_in})")
        report["by_truncation"] = trunc_table
        print_rate_table(f"by input truncation ({input_kind})", trunc_table)
        print_rate_table("by number of tables in the database",
                         sorted(rate_table(rows, lambda r: f"{len(schemas[r['db_id']].tables):>2} tables"),
                                key=lambda t: t[0]))
        _, inp_roundtrip_lost, _ = tokenizer_roundtrip(tokenizer, sorted({builder(r["db_id"]) for r in rows}))
        if inp_roundtrip_lost:
            print(f"\n  schema text characters the tokenizer cannot represent: {dict(inp_roundtrip_lost)}")

    # Join complexity: failure rate by number of tables the gold query uses.
    def gold_tables(r):
        n = len({t.lower() for _, t in _TABLE_REF.findall(r["gold_sql"])})
        return f"gold uses {min(n, 4)}{'+' if n >= 4 else ''} table(s)"

    join_table = sorted(rate_table(rows, gold_tables), key=lambda t: t[0])
    report["by_gold_tables"] = join_table
    print_rate_table("by number of tables in the gold query", join_table)

    # ---- 4. regeneration
    if model is not None:
        print(f"\n=== 4. Regenerating {args.regenerate} failing questions on {args.device}")
        regen = regenerate(model, rows, args.regenerate)
        report["regeneration"] = regen
        for item in regen:
            print(f"  {item['id']:<16} match={item['match']}")
            if not item["match"]:
                print(f"     saved:       {item['saved']}")
                print(f"     regenerated: {item['regenerated']}")
        print(f"  {sum(i['match'] for i in regen)}/{len(regen)} identical to the saved predictions")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(f"\nwrote {args.out}")
    return report


if __name__ == "__main__":
    main()
