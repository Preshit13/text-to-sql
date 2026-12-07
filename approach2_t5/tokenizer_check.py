"""Check which characters in our SQL and schemas each T5 tokenizer can't represent.

T5's SentencePiece vocabulary was built from natural-language web text, so some
characters that SQL needs may be missing. A missing character is encoded as
<unk> (or changed by Unicode normalization), so a model trained on it can never
output it. This script loads only the tokenizers (no model weights) and
reports, for each candidate checkpoint:

- every character from the gold SQL (spider train/dev, bird dev) and from the
  serialized schemas that does not survive encode -> decode, with an example;
- which common SQL operators (<, <=, >=, !=, <>, ||, ...) do not survive;
- how many whole gold queries do not survive.

It does not change anything. Run from the repo root:

    python -m approach2_t5.tokenizer_check            # the tokenizers as published
    python -m approach2_t5.tokenizer_check --fixed    # as we train with them

``--fixed`` loads each tokenizer through approach2_t5.modeling.load_tokenizer,
i.e. with "<" and "`" added and the pre-tokenizer fix, and checks that only the
accepted one-off characters (ACCEPTED_LOST) are still lost.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import dataclass, field

from common import paths
from common.io_utils import read_jsonl
from common.schema import load_schemas, serialize_schema

# Edit this list to compare other checkpoints.
CANDIDATE_CHECKPOINTS = [
    "google-t5/t5-base",
    "google/flan-t5-base",
]

# (dataset, split) files whose gold SQL is checked. Their tables.json files
# provide the schema text.
DATA_SPLITS = [("spider", "train"), ("spider", "dev"), ("bird", "dev")]

# Operators and symbols that SQL queries need, checked as whole strings.
SQL_TOKENS = [
    "<", "<=", ">", ">=", "=", "!=", "<>", "||", "%", "*", "(", ")", ",", ".",
    ";", "'", '"', "`", "-", "+", "/", "{", "}", "[", "]", "~", "^", "\\", "_",
]

SNIPPET_RADIUS = 40

# Characters we decided to leave unrepresentable: each appears in a single
# literal or name, too rare to be worth a new token.
ACCEPTED_LOST = {"í", "ǵ"}  # í, ǵ


# ---------------------------------------------------------------------------
# Collecting the text to check
# ---------------------------------------------------------------------------


@dataclass
class Corpus:
    """The texts to check, and which characters they contain."""

    sql: list[str] = field(default_factory=list)
    schema: list[str] = field(default_factory=list)
    # How many gold queries / schema texts contain each character.
    sql_char_counts: Counter = field(default_factory=Counter)
    schema_char_counts: Counter = field(default_factory=Counter)
    # The first text that contains each character, for the report.
    examples: dict[str, str] = field(default_factory=dict)


def collect_corpus() -> Corpus:
    """Read gold SQL and serialize every schema of the DATA_SPLITS files."""
    corpus = Corpus()
    for dataset, split in DATA_SPLITS:
        for row in read_jsonl(paths.jsonl_path(dataset, split)):
            corpus.sql.append(" ".join(row["gold_sql"].split()))

    seen_tables_json = set()
    for dataset, split in DATA_SPLITS:
        tables_path = paths.tables_json(dataset, split)
        if tables_path in seen_tables_json:
            continue
        seen_tables_json.add(tables_path)
        for schema in load_schemas(tables_path).values():
            corpus.schema.append(
                serialize_schema(schema, include_types=True, include_keys=True)
            )

    for texts, counts in ((corpus.sql, corpus.sql_char_counts), (corpus.schema, corpus.schema_char_counts)):
        for text in texts:
            for char in set(text):
                counts[char] += 1
                corpus.examples.setdefault(char, text)
    return corpus


def snippet(text: str, needle: str) -> str:
    """The part of ``text`` around the first ``needle``, for display."""
    index = text.find(needle)
    start = max(0, index - SNIPPET_RADIUS)
    end = min(len(text), index + len(needle) + SNIPPET_RADIUS)
    return ("..." if start > 0 else "") + text[start:end] + ("..." if end < len(text) else "")


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def round_trip(tokenizer, text: str) -> str:
    """Encode then decode ``text``, the way we will in training and inference.

    No special tokens are added, and <unk> is kept in the output so missing
    characters are visible. clean_up_tokenization_spaces is off, because it
    removes spaces before punctuation (" ," -> ","), which rewrites SQL.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def survives(tokenizer, piece: str) -> tuple[bool, str]:
    """Whether ``piece`` survives a round trip, both attached to and spaced from text.

    Returns (ok, what the first failing probe decoded to).
    """
    for probe in (f"a{piece}b", f"a {piece} b"):
        decoded = round_trip(tokenizer, probe)
        if decoded != probe:
            return False, decoded
    return True, ""


@dataclass
class CheckpointReport:
    checkpoint: str
    vocab_size: int
    lost_chars: list[tuple[str, str]]       # (char, what its probe decoded to)
    lost_sql_tokens: list[tuple[str, str]]
    failed_queries: int
    failed_without_lost_chars: list[tuple[str, str]]   # (query, decoded) for other causes
    cleanup_changes: int                    # queries changed by the default decode cleanup


def check_checkpoint(checkpoint: str, corpus: Corpus, fixed: bool = False) -> CheckpointReport:
    """Check one tokenizer. With ``fixed``, load it the way training does (modeling.load_tokenizer)."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    # Silence "sequence is longer than the model maximum": we only encode, never run the model.
    hf_logging.set_verbosity_error()
    if fixed:
        from approach2_t5.modeling import load_tokenizer

        tokenizer, _ = load_tokenizer(checkpoint)
        label = f"{checkpoint} + SQL tokens"
    else:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        label = checkpoint

    all_chars = sorted(set(corpus.sql_char_counts) | set(corpus.schema_char_counts))
    lost_chars = []
    for char in all_chars:
        if char.isspace():  # inputs and targets are whitespace-normalized
            continue
        ok, decoded = survives(tokenizer, char)
        if not ok:
            lost_chars.append((char, decoded))

    lost_sql_tokens = []
    for token in SQL_TOKENS:
        ok, decoded = survives(tokenizer, token)
        if not ok:
            lost_sql_tokens.append((token, decoded))

    lost_set = {char for char, _ in lost_chars}
    failed = 0
    other_failures = []
    cleanup_changes = 0
    for query in corpus.sql:
        decoded = round_trip(tokenizer, query)
        if decoded != query:
            failed += 1
            if not lost_set & set(query):
                other_failures.append((query, decoded))
        default_decoded = tokenizer.decode(tokenizer.encode(query, add_special_tokens=False))
        if default_decoded != decoded:
            cleanup_changes += 1

    return CheckpointReport(
        checkpoint=label,
        vocab_size=len(tokenizer),
        lost_chars=lost_chars,
        lost_sql_tokens=lost_sql_tokens,
        failed_queries=failed,
        failed_without_lost_chars=other_failures,
        cleanup_changes=cleanup_changes,
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_report(report: CheckpointReport, corpus: Corpus) -> None:
    n_sql = len(corpus.sql)
    print(f"\n=== {report.checkpoint}  (vocab size {report.vocab_size}) ===")

    print(f"\nCharacters that do not survive a round trip: {len(report.lost_chars)}")
    if report.lost_chars:
        print(f"  {'char':<6} {'code':<7} {'#sql':>5} {'#schema':>7}  decoded probe -> example")
        for char, decoded in sorted(
            report.lost_chars,
            key=lambda item: (-corpus.sql_char_counts[item[0]], -corpus.schema_char_counts[item[0]]),
        ):
            print(
                f"  {char!r:<6} U+{ord(char):04X} {corpus.sql_char_counts[char]:>5} "
                f"{corpus.schema_char_counts[char]:>7}  {decoded!r} -> "
                f"{snippet(corpus.examples[char], char)}"
            )

    print(f"\nSQL operators that do not survive: {len(report.lost_sql_tokens)}")
    for token, decoded in report.lost_sql_tokens:
        example = next((q for q in corpus.sql if token in q), None)
        where = snippet(example, token) if example else "(not in the gold SQL)"
        print(f"  {token!r:<6} 'a {token} b' -> {decoded!r:<16} e.g. {where}")

    print(
        f"\nGold queries that do not survive: {report.failed_queries} / {n_sql} "
        f"({100.0 * report.failed_queries / n_sql:.2f}%)"
    )
    print(f"  of these, without any lost character: {len(report.failed_without_lost_chars)}")
    for query, decoded in report.failed_without_lost_chars[:3]:
        print(f"    original: {query[:150]}")
        print(f"    decoded:  {decoded[:150]}")
    print(
        f"  queries the default decode() changes further (clean_up_tokenization_spaces): "
        f"{report.cleanup_changes}"
    )


def print_summary(reports: list[CheckpointReport], corpus: Corpus) -> None:
    n_sql = len(corpus.sql)
    print("\n=== Summary ===")
    print(f"{'checkpoint':<24} {'lost chars':>10} {'lost ops':>9} {'failed gold SQL':>16}")
    for report in reports:
        print(
            f"{report.checkpoint:<24} {len(report.lost_chars):>10} "
            f"{len(report.lost_sql_tokens):>9} "
            f"{100.0 * report.failed_queries / n_sql:>15.2f}%"
        )

    # Split the lost characters by how often they appear in the gold SQL.
    lost_everywhere = set.intersection(*({c for c, _ in r.lost_chars} for r in reports))
    in_sql = sorted((c for c in lost_everywhere if corpus.sql_char_counts[c]),
                    key=lambda c: -corpus.sql_char_counts[c])
    schema_only = sorted(c for c in lost_everywhere if not corpus.sql_char_counts[c])
    print(f"\nLost in every checkpoint and used in gold SQL: {in_sql}")
    print(f"Lost in every checkpoint, schema text only:     {schema_only}")

    print(
        """
=== Recommendation (nothing is applied yet) ===
Decode with clean_up_tokenization_spaces=False in training and inference.

For each missing character there are two fixes:

1. Add tokens (tokenizer.add_tokens([...]) + model.resize_token_embeddings).
   + Exact: the model reads and writes the real character, no post-processing.
   + Simple to get right; the tokenizer is saved with the checkpoint.
   - The new embeddings start random and are learned only from fine-tuning
     examples, so rare characters are learned poorly.
   - Every later checkpoint and the inference code must use the saved tokenizer.

2. Reversible substitution (e.g. "<" -> a word or symbol the vocab has).
   + No new parameters; uses embeddings the model already knows.
   - Must be applied to inputs (schema, evidence, sample values) and undone on
     outputs, and the replacement must never appear in the real data, or the
     inverse corrupts queries. Bugs here silently lower execution accuracy.
   - The model sees a symbol whose meaning it must relearn anyway.

Suggested split: add tokens for the few SQL operator characters that appear in
many gold queries (they get plenty of training signal), and accept the loss or
use a substitution for rare characters that appear only in literals or schema
names. Re-run this script after the change: it should report 0 failed gold SQL
apart from cases you decide to accept."""
    )


def fixed_verdict(report: CheckpointReport, corpus: Corpus) -> tuple[bool, list[str]]:
    """Whether a fixed tokenizer loses only ACCEPTED_LOST characters, and why not if it doesn't.

    Lost operators that never occur in the gold SQL or schemas (e.g. "{", "~")
    are listed in the report but do not fail the check.
    """
    problems = []
    unexpected = sorted({c for c, _ in report.lost_chars} - ACCEPTED_LOST)
    if unexpected:
        problems.append(f"unexpected lost characters: {unexpected}")
    used_ops = [
        t for t, _ in report.lost_sql_tokens
        if any(t in text for text in corpus.sql) or any(t in text for text in corpus.schema)
    ]
    if used_ops:
        problems.append(f"lost SQL operators that occur in the data: {used_ops}")
    if report.failed_without_lost_chars:
        problems.append(
            f"{len(report.failed_without_lost_chars)} gold queries fail without any lost character"
        )
    return not problems, problems


def print_fixed_summary(reports: list[CheckpointReport], corpus: Corpus) -> bool:
    n_sql = len(corpus.sql)
    print("\n=== Summary (with SQL tokens added) ===")
    print(f"accepted lost characters: {sorted(ACCEPTED_LOST)}")
    all_ok = True
    for report in reports:
        ok, problems = fixed_verdict(report, corpus)
        all_ok &= ok
        lost = sorted(c for c, _ in report.lost_chars)
        unused_ops = [t for t, _ in report.lost_sql_tokens]
        print(
            f"{'OK  ' if ok else 'FAIL'} {report.checkpoint}: lost {lost}, "
            f"failed gold SQL {report.failed_queries} / {n_sql}"
            + (f" (also lost, unused in the data: {unused_ops})" if unused_ops and ok else "")
        )
        for problem in problems:
            print(f"       {problem}")
    return all_ok


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="check the tokenizers with '<' and '`' added, as loaded for training",
    )
    args = parser.parse_args(argv)

    print(f"HF_HOME = {os.environ.get('HF_HOME', '(not set: default cache)')}")
    corpus = collect_corpus()
    print(
        f"Checked {len(corpus.sql)} gold queries and {len(corpus.schema)} schemas: "
        f"{len(corpus.sql_char_counts)} distinct characters in SQL, "
        f"{len(corpus.schema_char_counts)} in schemas."
    )
    reports = []
    for checkpoint in CANDIDATE_CHECKPOINTS:
        report = check_checkpoint(checkpoint, corpus, fixed=args.fixed)
        print_report(report, corpus)
        reports.append(report)
    if args.fixed:
        if not print_fixed_summary(reports, corpus):
            raise SystemExit(1)
    else:
        print_summary(reports, corpus)


if __name__ == "__main__":
    main()
