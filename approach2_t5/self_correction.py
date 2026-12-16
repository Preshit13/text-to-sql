"""Self-correction for T5: beam fallback, then error-guided repair of the failed candidates.

Why not shared/self_correction.py as is: its "reprompt" strategy needs a chat-style
``model.repair(question, db_id, failed_sql, error, evidence)``. T5TextToSQL has none, so
``self_correct`` silently uses its "fallback" strategy, which is the same as our fallback
setting. Two details of that fallback also hurt T5: an empty candidate counts as a query
that runs (SQLite executes "" without an error), and it decodes twice per question with
different beam widths. Re-decoding with the error message appended to the input is also not
an option: the fine-tuned model has never seen such inputs, and each attempt costs another
beam search.

What this module does instead, per question:

1. Fallback: the beam candidates in order, the first that runs (empty ones skipped).
2. If none runs: repair each candidate in beam order, guided by its SQLite error and the
   schema, for up to ``max_rounds`` errors in a row (fixing one error can uncover the
   next). The first repaired query that runs wins. Repairs:
   - ``no such column: T2.c``: a near miss of a column of T2's table becomes that column;
     otherwise, if exactly one other table of the query has ``c``, the alias switches to
     that table's (not if that would turn a join condition into ``X = X``).
   - ``no such column: c`` (unqualified): a near miss of a column of a table in the query.
   - ``no such table: t``: a near miss of a real table.
   - any error, when the query uses a schema name that needs quotes (``Free Meal Count
     (K-12)``) without them: backticks around those names.
3. If nothing runs, the first candidate is kept.

Step 1 is the spiderbird_retrieval_fallback setting; steps 1 to 3 are
spiderbird_retrieval_selfcorrect_on. Repairs only make a query run; they can't check its
answer, so the effect on EX has to be measured.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Sequence

from approach2_t5.error_analysis import _segments, names_needing_quotes, quote_names, unquoted_names
from eval.evaluate import EVAL_TIMEOUT
from eval.sql_exec import execute_sql

COLUMN_CUTOFF = 0.8
TABLE_CUTOFF = 0.75

_REF = re.compile(r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\w+)(?:\s+(?:AS\s+)?(?!(?:ON|WHERE|JOIN|INNER|LEFT|RIGHT|"
                  r"OUTER|CROSS|NATURAL|GROUP|ORDER|LIMIT|UNION|EXCEPT|INTERSECT|HAVING|USING)\b)(\w+))?", re.I)


def run_error(db_path: str, sql: str, timeout: float = EVAL_TIMEOUT) -> str | None:
    """None if ``sql`` runs, otherwise SQLite's error. An empty query counts as an error."""
    sql = " ".join((sql or "").split()).rstrip(";").strip()
    if not sql:
        return "empty query"
    _, err = execute_sql(db_path, sql, timeout=timeout, max_rows=1)
    return err


def query_tables(sql: str, schema) -> dict[str, tuple[str, str]]:
    """Lowercased qualifier -> (schema table name, qualifier as written), for each table of
    ``schema`` that ``sql`` references in FROM/JOIN. Qualifiers are the alias, if any, and
    the table name itself."""
    names = {t.name.lower(): t.name for t in schema.tables}
    refs: dict[str, tuple[str, str]] = {}
    for table, alias in _REF.findall(sql):
        real = names.get(table.strip('`"').lower())
        if real is None:
            continue
        refs.setdefault(real.lower(), (real, _ident(real)))
        if alias:
            refs[alias.lower()] = (real, alias)
    return refs


def _columns(schema, table: str) -> list[str]:
    return [c.name for t in schema.tables if t.name == table for c in t.columns]


def _ident(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_]\w*", name) else f"`{name}`"


def _replace_outside_literals(sql: str, pattern: re.Pattern, new: str) -> str:
    return "".join(text if quoted else pattern.sub(lambda _: new, text) for text, quoted in _segments(sql))


def _fix_column(sql: str, error: str, schema) -> str | None:
    match = re.match(r"no such column: (.+)$", error)
    if not match:
        return None
    ref = match.group(1).strip()
    qualifier, _, column = ref.rpartition(".")
    column = column.strip('`"')
    refs = query_tables(sql, schema)
    if qualifier:
        table = refs.get(qualifier.lower(), (None, None))[0]
        old = re.compile(rf"(?<![\w.]){re.escape(qualifier)}\s*\.\s*[`\"]?{re.escape(column)}[`\"]?(?!\w)", re.I)
        if table is not None:
            near = difflib.get_close_matches(column.lower(), [c.lower() for c in _columns(schema, table)],
                                             n=1, cutoff=COLUMN_CUTOFF)
            if near:
                real = next(c for c in _columns(schema, table) if c.lower() == near[0])
                return _replace_outside_literals(sql, old, f"{qualifier}.{_ident(real)}")
        # Other tables of the query that have the column, each with its qualifier
        # (the alias if it has one, else the table name).
        by_table: dict[str, str] = {}
        for q, (t, written) in refs.items():
            if t == table or not any(c.lower() == column.lower() for c in _columns(schema, t)):
                continue
            if q != t.lower():
                by_table[t] = written
            else:
                by_table.setdefault(t, written)
        if len(by_table) != 1:
            return None
        (owner_table, owner), = by_table.items()
        real = next(c for c in _columns(schema, owner_table) if c.lower() == column.lower())
        fixed = _replace_outside_literals(sql, old, f"{owner}.{_ident(real)}")
        new_ref = re.escape(f"{owner}.{_ident(real)}")
        if re.search(rf"(?<![\w.]){new_ref}\s*=\s*{new_ref}(?!\w)", fixed, re.I):
            return None  # the join condition would compare a column with itself
        return fixed
    candidates = sorted({c for t, _ in refs.values() for c in _columns(schema, t)})
    near = difflib.get_close_matches(column.lower(), [c.lower() for c in candidates], n=1, cutoff=COLUMN_CUTOFF)
    if not near:
        return None
    real = next(c for c in candidates if c.lower() == near[0])
    old = re.compile(rf"(?<![\w.`\"]){re.escape(column)}(?![\w`\"])", re.I)
    return _replace_outside_literals(sql, old, _ident(real))


def _fix_table(sql: str, error: str, schema) -> str | None:
    match = re.match(r"no such table: (?:main\.)?(.+)$", error)
    if not match:
        return None
    name = match.group(1).strip().strip('`"')
    tables = [t.name for t in schema.tables]
    near = difflib.get_close_matches(name.lower(), [t.lower() for t in tables], n=1, cutoff=TABLE_CUTOFF)
    if not near:
        return None
    real = next(t for t in tables if t.lower() == near[0])
    old = re.compile(rf"(\b(?:FROM|JOIN)\s+)[`\"]?{re.escape(name)}[`\"]?(?!\w)", re.I)
    fixed = "".join(text if quoted else old.sub(lambda m: m.group(1) + _ident(real), text)
                    for text, quoted in _segments(sql))
    return fixed if fixed != sql else None


def repair_sql(sql: str, error: str, schema) -> str | None:
    """One repair of ``sql`` for SQLite ``error``, or None if no repair applies."""
    names = names_needing_quotes(schema)
    if unquoted_names(sql, names):
        return quote_names(sql, names)
    for fix in (_fix_column, _fix_table):
        fixed = fix(sql, error, schema)
        if fixed is not None and fixed != sql:
            return fixed
    return None


def first_that_runs(candidates: Sequence[str], db_path: str) -> tuple[int | None, list[dict[str, Any]]]:
    """(index of the first candidate that runs or None, attempts as {"sql", "error"} dicts)."""
    attempts = []
    for i, sql in enumerate(candidates):
        error = run_error(db_path, sql)
        attempts.append({"sql": sql, "error": error})
        if error is None:
            return i, attempts
    return None, attempts


def fallback(candidates: Sequence[str], db_path: str) -> tuple[str, str, list[dict[str, Any]]]:
    """(sql, source, attempts): the first candidate that runs, else the first candidate."""
    index, attempts = first_that_runs(candidates, db_path)
    if index is None:
        return (candidates[0] if candidates else ""), "none ran", attempts
    return candidates[index], f"beam {index}", attempts


def self_correct(candidates: Sequence[str], db_path: str, schema,
                 max_rounds: int = 3) -> tuple[str, str, list[dict[str, Any]]]:
    """(sql, source, attempts): fallback, then error-guided repair of each candidate."""
    sql, source, attempts = fallback(candidates, db_path)
    if source != "none ran":
        return sql, source, attempts
    for i, attempt in enumerate(list(attempts)):
        current, error = attempt["sql"], attempt["error"]
        if not (current or "").strip():
            continue
        for round_ in range(1, max_rounds + 1):
            fixed = repair_sql(current, error, schema)
            if fixed is None:
                break
            error = run_error(db_path, fixed)
            attempts.append({"sql": fixed, "error": error, "repair_of": i, "round": round_})
            if error is None:
                return fixed, f"beam {i} repaired", attempts
            current = fixed
    return sql, source, attempts
