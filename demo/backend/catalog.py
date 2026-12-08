"""The databases the demo offers: Spider dev and BIRD dev, their schemas and example questions."""

from __future__ import annotations

import os
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from common import paths
from common.io_utils import read_jsonl
from common.schema import Schema, load_schemas


@dataclass(frozen=True)
class DatasetSource:
    """Where one dataset split's files are.

    Attributes:
        id: ``"spider"`` or ``"bird"``; also the dataset name the models use.
        name: Display name.
        split: The split shown (``"dev"``).
        tables_json: The split's tables.json.
        db_root: Databases are ``<db_root>/<db_id>/<db_id>.sqlite``.
        questions_jsonl: Shared-format questions, for the database list and examples.
    """

    id: str
    name: str
    split: str
    tables_json: str
    db_root: str
    questions_jsonl: str

    def db_path(self, db_id: str) -> str:
        return os.path.join(self.db_root, db_id, db_id + ".sqlite")

    def available(self) -> bool:
        return all(os.path.exists(p) for p in (self.tables_json, self.db_root, self.questions_jsonl))


def default_sources() -> list[DatasetSource]:
    """Spider dev and BIRD dev, at the locations in common/paths.py."""
    return [
        DatasetSource(
            id="spider",
            name="Spider",
            split="dev",
            tables_json=paths.tables_json("spider", "dev"),
            db_root=os.path.join(paths.SPIDER_DIR, "database"),
            questions_jsonl=paths.jsonl_path("spider", "dev"),
        ),
        DatasetSource(
            id="bird",
            name="BIRD",
            split="dev",
            tables_json=paths.tables_json("bird", "dev"),
            db_root=os.path.join(paths.BIRD_DEV_DIR, "dev_databases"),
            questions_jsonl=paths.jsonl_path("bird", "dev"),
        ),
    ]


class UnknownDatabase(KeyError):
    pass


class Catalog:
    """Lazily loads each dataset's schemas and questions, once, and serves them.

    A dataset whose files are missing is left out. Only databases that have
    dev questions, a schema, and a SQLite file are listed.
    """

    def __init__(self, sources: list[DatasetSource] | None = None):
        sources = default_sources() if sources is None else sources
        self.sources = {s.id: s for s in sources if s.available()}
        self._lock = threading.Lock()
        self._schemas: dict[str, dict[str, Schema]] = {}
        self._questions: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def _load(self, dataset: str) -> None:
        with self._lock:
            if dataset in self._schemas:
                return
            source = self.sources[dataset]
            schemas = load_schemas(source.tables_json)
            questions: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in read_jsonl(source.questions_jsonl):
                questions[row["db_id"]].append(row)
            self._questions[dataset] = {
                db_id: rows
                for db_id, rows in questions.items()
                if db_id in schemas and os.path.isfile(source.db_path(db_id))
            }
            self._schemas[dataset] = schemas

    def source(self, dataset: str) -> DatasetSource:
        if dataset not in self.sources:
            raise UnknownDatabase(f"Unknown dataset {dataset!r}")
        return self.sources[dataset]

    def databases(self, dataset: str) -> list[dict[str, Any]]:
        self.source(dataset)
        self._load(dataset)
        schemas = self._schemas[dataset]
        return [
            {
                "db_id": db_id,
                "table_count": len(schemas[db_id].tables),
                "question_count": len(rows),
            }
            for db_id, rows in sorted(self._questions[dataset].items())
        ]

    def schema(self, dataset: str, db_id: str) -> Schema:
        self.source(dataset)
        self._load(dataset)
        if db_id not in self._questions[dataset]:
            raise UnknownDatabase(f"Unknown database {db_id!r} in {self.sources[dataset].name}")
        return self._schemas[dataset][db_id]

    def db_path(self, dataset: str, db_id: str) -> str:
        self.schema(dataset, db_id)
        return self.source(dataset).db_path(db_id)

    def questions(self, dataset: str, db_id: str) -> list[dict[str, Any]]:
        self.schema(dataset, db_id)
        return self._questions[dataset][db_id]


def schema_to_json(schema: Schema) -> dict[str, Any]:
    """A schema as JSON for the UI: tables, typed columns, keys, foreign keys."""
    fks_by_column: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for fk in schema.foreign_keys:
        fks_by_column[(fk.from_table.lower(), fk.from_column.lower())].append(
            {"table": fk.to_table, "column": fk.to_column}
        )
    return {
        "db_id": schema.db_id,
        "tables": [
            {
                "name": table.name,
                "primary_key": list(table.primary_key),
                "columns": [
                    {
                        "name": column.name,
                        "type": column.type,
                        "is_primary_key": column.is_primary_key,
                        "references": fks_by_column.get((table.name.lower(), column.name.lower()), []),
                    }
                    for column in table.columns
                ],
            }
            for table in schema.tables
        ],
        "foreign_keys": [
            {
                "from_table": fk.from_table,
                "from_column": fk.from_column,
                "to_table": fk.to_table,
                "to_column": fk.to_column,
            }
            for fk in schema.foreign_keys
        ],
    }


# ---------------------------------------------------------------------------
# Example questions
# ---------------------------------------------------------------------------

_SPACES = re.compile(r"\s+")


def _sql_kind(sql: str) -> str:
    """A rough category of a query, used to pick varied examples."""
    s = " " + _SPACES.sub(" ", sql.lower()) + " "
    if " join " in s:
        return "join"
    if " group by " in s:
        return "group"
    if " order by " in s:
        return "order"
    if re.search(r"\b(avg|max|min|sum)\s*\(", s):
        return "aggregate"
    if "count(" in s.replace(" (", "("):
        return "count"
    if " where " in s:
        return "filter"
    return "other"


def pick_examples(rows: list[dict[str, Any]], n: int = 6, max_length: int = 110) -> list[dict[str, Any]]:
    """Choose up to ``n`` short, varied questions from one database's dev questions.

    Paraphrases of the same query (Spider has many) are dropped by comparing
    gold SQL. Questions are taken round-robin over query kinds (join, group
    by, order by, aggregate, count, filter), shortest first in each kind, so
    the examples show different things. The result is deterministic.
    """
    by_sql: dict[str, dict[str, Any]] = {}
    for row in rows:
        question = _SPACES.sub(" ", row["question"]).strip()
        if not question:
            continue
        key = _SPACES.sub(" ", row.get("gold_sql", "")).strip().lower()
        best = by_sql.get(key)
        if best is None or len(question) < len(best["question"]):
            by_sql[key] = {"question": question, "evidence": row.get("evidence"), "sql": row.get("gold_sql", "")}

    candidates = sorted(by_sql.values(), key=lambda r: (len(r["question"]), r["question"]))
    short = [c for c in candidates if len(c["question"]) <= max_length]
    if len(short) < n:
        short = candidates

    kinds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in short:
        kinds[_sql_kind(c["sql"])].append(c)
    order = ["count", "filter", "order", "aggregate", "group", "join", "other"]
    queues = [kinds[k] for k in order if kinds.get(k)]

    picked: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    while len(picked) < n and any(queues):
        for queue in queues:
            while queue and queue[0]["question"].lower() in seen_questions:
                queue.pop(0)
            if queue and len(picked) < n:
                choice = queue.pop(0)
                seen_questions.add(choice["question"].lower())
                picked.append(choice)
    return [{"question": p["question"], "evidence": p["evidence"] or None} for p in picked]
