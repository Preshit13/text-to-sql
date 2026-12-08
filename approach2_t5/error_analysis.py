"""Error analysis for a predictions file: why do predicted queries fail to execute?

Run from the repo root::

    python -m approach2_t5.error_analysis \
        --pred outputs/t5_spider_base/predictions/spider_dev.jsonl --dataset spider --split dev \
        --config configs/t5_spider_base.yaml --checkpoint outputs/t5_spider_base/best \
        [--regenerate 10] [--out report.json]

Sections of the report:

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
3. Failure rates by database, by Spider difficulty (from dev.json "sql" and the
   official script's Evaluator.eval_hardness), and by whether the input was truncated
   at max_input_length.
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
from eval.sql_exec import execute_sql

EXEC_TIMEOUT = 30.0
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


def execute_all(rows: list[dict[str, Any]], dataset: str, split: str) -> None:
    """Add "error" (None if the prediction ran) and "error_type" to each row."""
    for r in rows:
        db = paths.db_path(dataset, r["db_id"], split)
        sql = " ".join(r["pred_sql"].split()).rstrip(";").strip() or "SELECT"
        _, err = execute_sql(db, sql, timeout=EXEC_TIMEOUT)
        r["error"] = err
        r["error_type"] = error_type(err) if err else None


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
    args = parser.parse_args(argv)

    from approach2_t5.preprocess import SchemaOptions, SchemaTextBuilder, format_input, load_config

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

    # ---- 1. execution errors
    execute_all(rows, args.dataset, args.split)
    failed = [r for r in rows if r["error"]]
    print(f"{len(rows)} predictions, {len(failed)} failed to execute "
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

    # ---- 3. clustering
    print("\n=== 3. Where do failures cluster?")
    db_table = rate_table(rows, lambda r: r["db_id"])
    report["by_db"] = db_table
    print_rate_table("by database (top 15 by failures)", db_table, limit=15)

    hardness = spider_hardness(args.split) if args.dataset == "spider" else None
    if hardness is not None and len(hardness) == len(read_jsonl(paths.jsonl_path(args.dataset, args.split))):
        index = {g["id"]: i for i, g in enumerate(read_jsonl(paths.jsonl_path(args.dataset, args.split)))}
        for r in rows:
            r["hardness"] = hardness[index[r["id"]]]
        order = {"easy": 0, "medium": 1, "hard": 2, "extra": 3}
        hard_table = sorted(rate_table(rows, lambda r: r["hardness"]), key=lambda t: order.get(t[0], 9))
        report["by_hardness"] = hard_table
        print_rate_table("by Spider difficulty", hard_table)

    if tokenizer is not None:
        builder = SchemaTextBuilder(args.dataset, args.split, SchemaOptions.from_config(config))
        texts = [format_input(r["question"], r["db_id"], builder(r["db_id"]), r.get("evidence")) for r in rows]
        lengths = [len(ids) for ids in tokenizer(texts)["input_ids"]]
        for r, n in zip(rows, lengths):
            r["input_tokens"] = n
        trunc_table = rate_table(rows, lambda r: f"truncated (> {max_in})" if r["input_tokens"] > max_in
                                 else f"fits (<= {max_in})")
        report["by_truncation"] = trunc_table
        print_rate_table("by input truncation", trunc_table)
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
