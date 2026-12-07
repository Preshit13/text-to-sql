"""Build T5 input/target pairs from the shared JSONL data.

Each example becomes::

    input_text:  "<question> | <db_id> | <serialized schema>", or for BIRD
                 questions that have evidence
                 "<question> | evidence: <evidence> | <db_id> | <serialized schema>"
    target_text: the gold SQL, whitespace collapsed to single spaces

The evidence comes before the schema so that truncation at max_input_length
(which cuts from the end) only ever cuts schema text, never the evidence.

The schema text comes from common.schema.serialize_schema, with the options in
the config's ``schema:`` section, so it matches what the other approaches see.

CLI (from the repo root)::

    python -m approach2_t5.preprocess --config configs/t5_spider_base.yaml --split train
    python -m approach2_t5.preprocess --config configs/t5_spider_base.yaml --split dev --out

The CLI prints the number of examples and the token length distribution of
inputs and targets for the config's tokenizer. ``--out`` also writes the
examples as JSONL under outputs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import yaml

from common import paths
from common.io_utils import read_jsonl, write_jsonl
from common.schema import load_schemas, serialize_schema

FIELD_SEPARATOR = " | "

# A quoted SQL string or identifier: '...' or "..." (a doubled quote inside is
# an escaped quote) or `...`. Whitespace inside these is part of the value.
_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`")
_WHITESPACE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(path: str) -> dict[str, Any]:
    """Read a YAML experiment config (see configs/example.yaml)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class SchemaOptions:
    """The options passed to serialize_schema, read from the config's ``schema:`` section."""

    include_types: bool = False
    include_keys: bool = False
    sample_values: int = 0
    lowercase: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "SchemaOptions":
        section = config.get("schema") or {}
        return cls(
            include_types=bool(section.get("include_types", False)),
            include_keys=bool(section.get("include_keys", False)),
            sample_values=int(section.get("sample_values", 0)),
            lowercase=bool(section.get("lowercase", False)),
        )


RETRIEVAL_MODES = ("adaptive", "fixed")


@dataclass(frozen=True)
class RetrievalOptions:
    """Table retrieval settings, read from the config's optional ``retrieval:`` section.

    Without the section (or with ``enabled: false``), inputs use the full
    schema, exactly as before retrieval existed.

    Attributes:
        enabled: Select tables with shared.retrieval.TableRetriever.
        embedding_model: sentence-transformers model for the retriever.
        mode: ``"adaptive"``: keep tables (in score order) while the full
            input stays within training.max_input_length, removing nothing
            when the full schema fits. ``"fixed"``: keep tables while the
            schema text alone stays within ``schema_budget`` tokens.
        schema_budget: Schema token budget for ``mode: fixed``.
        expand_foreign_keys: Also add join bridge tables, if they fit.
    """

    enabled: bool = False
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    mode: str = "adaptive"
    schema_budget: int | None = None
    expand_foreign_keys: bool = True

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RetrievalOptions":
        section = config.get("retrieval") or {}
        budget = section.get("schema_budget")
        options = cls(
            enabled=bool(section.get("enabled", False)),
            embedding_model=str(section.get("embedding_model", cls.embedding_model)),
            mode=str(section.get("mode", cls.mode)),
            schema_budget=None if budget is None else int(budget),
            expand_foreign_keys=bool(section.get("expand_foreign_keys", True)),
        )
        if options.mode not in RETRIEVAL_MODES:
            raise ValueError(f"retrieval.mode must be one of {RETRIEVAL_MODES}, got {options.mode!r}")
        if options.enabled and options.mode == "fixed" and not options.schema_budget:
            raise ValueError("retrieval.mode 'fixed' needs retrieval.schema_budget")
        return options


DATASETS = ("spider", "bird")


def train_datasets(config: Mapping[str, Any]) -> list[str]:
    """Datasets to train on: the config's ``train_datasets`` list, or ``[dataset]``."""
    return _dataset_list(config, "train_datasets", [config["dataset"]])


def val_datasets(config: Mapping[str, Any]) -> list[str]:
    """Datasets whose val split is used for model selection: ``val_datasets``,
    or the training datasets."""
    return _dataset_list(config, "val_datasets", train_datasets(config))


def _dataset_list(config: Mapping[str, Any], key: str, default: list[str]) -> list[str]:
    value = config.get(key)
    if value is None:
        return list(default)
    names = [value] if isinstance(value, str) else list(value)
    unknown = [n for n in names if n not in DATASETS]
    if not names or unknown or len(set(names)) != len(names):
        raise ValueError(f"{key} must be a non-empty list of distinct names from {DATASETS}, got {value!r}")
    return names


# ---------------------------------------------------------------------------
# Text normalization and formatting
# ---------------------------------------------------------------------------


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace to one space and strip the ends."""
    return _WHITESPACE.sub(" ", text).strip()


def normalize_sql(sql: str) -> str:
    """Collapse whitespace in a SQL query to single spaces, outside of quotes.

    Whitespace inside string literals and quoted identifiers is kept as is,
    because there it is part of the value: ``name = 'a  b'`` and
    ``name = 'a b'`` are different queries. Spider's gold SQL has a few such
    literals, e.g. ``'Gottlieb ,  Becker'``.
    """
    parts = []
    position = 0
    for match in _QUOTED.finditer(sql):
        parts.append(_WHITESPACE.sub(" ", sql[position : match.start()]))
        parts.append(match.group())
        position = match.end()
    parts.append(_WHITESPACE.sub(" ", sql[position:]))
    return "".join(parts).strip()


def format_input(
    question: str, db_id: str, schema_text: str, evidence: str | None = None
) -> str:
    """Build the model input: ``question [| evidence: ...] | db_id | schema``.

    The evidence part is added only if ``evidence`` is non-empty after
    stripping whitespace. It goes before the schema, so truncating a long
    input cuts the end of the schema and never the evidence. Training and
    inference should both use this function, so the format is the same in both.
    """
    parts = [normalize_whitespace(question)]
    if evidence is not None and evidence.strip():
        parts.append("evidence: " + normalize_whitespace(evidence))
    parts += [db_id, schema_text]
    return FIELD_SEPARATOR.join(parts)


# ---------------------------------------------------------------------------
# Schema text, loaded and serialized once per database
# ---------------------------------------------------------------------------


class SchemaTextBuilder:
    """Serialized schema text for the databases of one dataset split.

    The split's tables.json is loaded once, when the builder is created. The
    text for each db_id is built the first time it is requested and then
    cached, so with ``sample_values > 0`` each SQLite database is opened only
    once, not once per question.
    """

    def __init__(self, dataset: str, split: str, options: SchemaOptions):
        self.dataset = dataset
        self.split = split
        self.options = options
        self.schemas = load_schemas(paths.tables_json(dataset, split))
        self._cache: dict[str, str] = {}

    def __call__(self, db_id: str) -> str:
        """Return the schema text for ``db_id``.

        Raises:
            KeyError: If ``db_id`` is not in this split's tables.json.
        """
        if db_id not in self._cache:
            if db_id not in self.schemas:
                raise KeyError(
                    f"db_id {db_id!r} not found in {paths.tables_json(self.dataset, self.split)}"
                )
            db_file = None
            if self.options.sample_values > 0:
                db_file = paths.db_path(self.dataset, db_id, self.split)
            self._cache[db_id] = serialize_schema(
                self.schemas[db_id],
                include_types=self.options.include_types,
                include_keys=self.options.include_keys,
                sample_values=self.options.sample_values,
                db_path=db_file,
                lowercase=self.options.lowercase,
            )
        return self._cache[db_id]


# ---------------------------------------------------------------------------
# Inputs with table retrieval (the config's retrieval: section)
# ---------------------------------------------------------------------------


class RetrievalInputs:
    """Build model inputs whose schema holds only the tables retrieval selects.

    Used by both :func:`build_examples` (training) and
    ``approach2_t5.model.T5TextToSQL`` (inference), so both see the same
    format. Table embeddings are computed once per database and cached.

    Args:
        dataset, split: Which tables.json to use (``common.paths.tables_json``).
        config: The experiment config: its ``schema:`` and ``retrieval:``
            sections, and ``training.max_input_length`` for the adaptive mode.
        tokenizer: The T5 tokenizer, for counting tokens. Load it with
            ``approach2_t5.modeling.load_tokenizer``.
        embedder: An object with ``encode(texts)``; default a
            SentenceTransformerEmbedder for ``retrieval.embedding_model``.
    """

    def __init__(self, dataset: str, split: str, config: Mapping[str, Any], tokenizer, embedder=None):
        from shared.retrieval import SentenceTransformerEmbedder, TableRetriever

        self.dataset = dataset
        self.split = split
        self.schema_options = SchemaOptions.from_config(config)
        self.options = RetrievalOptions.from_config(config)
        self.max_input_length = int((config.get("training") or {}).get("max_input_length", 512))
        self.tokenizer = tokenizer
        if embedder is None:
            embedder = SentenceTransformerEmbedder(self.options.embedding_model)
        self.retriever = TableRetriever(paths.tables_json(dataset, split), embedder)
        # Totals over every build() call, for the log line.
        self.questions = self.kept_tables = self.full_tables = self.reduced = 0

    def serialize_options(self, db_id: str) -> dict[str, Any]:
        """serialize_schema keyword arguments for ``db_id``, from the schema options."""
        options: dict[str, Any] = {
            "include_types": self.schema_options.include_types,
            "include_keys": self.schema_options.include_keys,
            "lowercase": self.schema_options.lowercase,
        }
        if self.schema_options.sample_values > 0:
            options["sample_values"] = self.schema_options.sample_values
            options["db_path"] = str(paths.db_path(self.dataset, db_id, self.split))
        return options

    def build(self, rows: Sequence[Mapping[str, Any]]) -> list[str]:
        """The model input of each row (dicts with question, db_id, evidence), in order."""
        queries = [(r["question"], r["db_id"], r.get("evidence")) for r in rows]
        all_scores = self.retriever.score_tables_batch(queries)
        texts = []
        for (question, db_id, evidence), scores in zip(queries, all_scores):
            serialize = self.serialize_options(db_id)

            def build_input(schema_text, q=question, d=db_id, e=evidence):
                return format_input(q, d, schema_text, e)

            if self.options.mode == "adaptive":
                mode = {"max_input_tokens": self.max_input_length, "build_input": build_input}
            else:
                mode = {"token_budget": self.options.schema_budget}
            selection = self.retriever.select(
                db_id, scores, tokenizer=self.tokenizer,
                expand_foreign_keys=self.options.expand_foreign_keys,
                serialize_options=serialize, **mode,
            )
            texts.append(build_input(self.retriever.schema_text(db_id, selection.tables, serialize)))

            num_tables = len(self.retriever.schemas[db_id].tables)
            self.questions += 1
            self.kept_tables += len(selection.tables)
            self.full_tables += num_tables
            self.reduced += len(selection.tables) < num_tables
        return texts

    def summary(self) -> str:
        """One line: average tables kept and how many inputs lost tables."""
        n = max(self.questions, 1)
        return (f"retrieval ({self.options.mode}) on {self.dataset} {self.split}: "
                f"{self.kept_tables / n:.2f} / {self.full_tables / n:.2f} tables kept on average, "
                f"{self.reduced}/{self.questions} inputs had tables removed")


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def build_examples(
    dataset: str,
    split: str,
    config: Mapping[str, Any],
    tokenizer=None,
    embedder=None,
) -> list[dict[str, str]]:
    """Build T5 training/eval examples for one dataset split.

    Args:
        dataset: ``"spider"`` or ``"bird"``. Passed separately from the config,
            so a model trained on one dataset can be evaluated on the other.
        split: ``"train"``, ``"val"``, ``"dev"``, or ``"test"`` (Spider only),
            as in data/processed/.
        config: The experiment config. Its ``schema:`` and ``retrieval:``
            sections are used here.
        tokenizer: Only used with retrieval enabled, to count tokens. Loaded
            from ``model_checkpoint`` if not given.
        embedder: Only used with retrieval enabled; see :class:`RetrievalInputs`.

    Returns:
        One dict per question, in file order, with keys ``id``, ``db_id``,
        ``input_text``, and ``target_text``.
    """
    rows = read_jsonl(paths.jsonl_path(dataset, split))

    if RetrievalOptions.from_config(config).enabled:
        if tokenizer is None:
            from approach2_t5.modeling import load_tokenizer

            tokenizer, _ = load_tokenizer(config["model_checkpoint"])
        inputs = RetrievalInputs(dataset, split, config, tokenizer, embedder)
        texts = inputs.build(rows)
        print(inputs.summary())
        return [
            {
                "id": row["id"],
                "db_id": row["db_id"],
                "input_text": text,
                "target_text": normalize_sql(row["gold_sql"]),
            }
            for row, text in zip(rows, texts)
        ]

    schema_text = SchemaTextBuilder(dataset, split, SchemaOptions.from_config(config))

    examples = []
    for row in rows:
        examples.append(
            {
                "id": row["id"],
                "db_id": row["db_id"],
                "input_text": format_input(
                    row["question"], row["db_id"], schema_text(row["db_id"]), row.get("evidence")
                ),
                "target_text": normalize_sql(row["gold_sql"]),
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Length statistics
# ---------------------------------------------------------------------------


def token_lengths(tokenizer, texts: Sequence[str]) -> list[int]:
    """Token count of each text, including the end-of-sequence token T5 adds."""
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]


def length_stats(lengths: Sequence[int], max_length: int) -> dict[str, float]:
    """Min, median, 95th percentile, max, and % of lengths above ``max_length``."""
    import numpy as np

    array = np.asarray(lengths)
    return {
        "min": int(array.min()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": int(array.max()),
        "pct_over": 100.0 * float((array > max_length).mean()),
    }


def _print_stats(name: str, stats: Mapping[str, float], max_length: int) -> None:
    print(
        f"  {name:<7} min {stats['min']:>4}  median {stats['median']:>6.0f}  "
        f"p95 {stats['p95']:>6.0f}  max {stats['max']:>5}  "
        f"> {max_length}: {stats['pct_over']:.1f}%"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_output_path(config: Mapping[str, Any], dataset: str, split: str) -> str:
    """outputs/<experiment_name>/preprocessed/<dataset>_<split>.jsonl (git-ignored)."""
    return os.path.join(
        paths.REPO_DIR,
        "outputs",
        config["experiment_name"],
        "preprocessed",
        f"{dataset}_{split}.jsonl",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="experiment YAML in configs/")
    parser.add_argument("--split", required=True, choices=["train", "val", "dev", "test"])
    parser.add_argument(
        "--dataset",
        choices=["spider", "bird"],
        help="dataset to preprocess (default: the config's dataset)",
    )
    parser.add_argument(
        "--out",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="write the examples as JSONL; without PATH, writes to "
        "outputs/<experiment_name>/preprocessed/<dataset>_<split>.jsonl",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    dataset = args.dataset or config["dataset"]
    training = config.get("training") or {}
    max_input_length = int(training.get("max_input_length", 512))
    max_target_length = int(training.get("max_target_length", 256))

    # Imported here so that building examples (and the tests) need no transformers.
    from transformers.utils import logging as hf_logging

    from approach2_t5.modeling import load_tokenizer

    # Silence the "sequence is longer than the model maximum" warning: measuring
    # those long sequences is the point of this script.
    hf_logging.set_verbosity_error()
    # The same tokenizer as training (with the added SQL tokens), so the
    # lengths match what the model sees. Loads no model weights.
    tokenizer, _ = load_tokenizer(config["model_checkpoint"])

    examples = build_examples(dataset, args.split, config, tokenizer=tokenizer)
    print(f"{dataset} {args.split}: {len(examples)} examples")
    print(f"schema options: {SchemaOptions.from_config(config)}")
    print(f"retrieval options: {RetrievalOptions.from_config(config)}")

    print(f"token lengths ({config['model_checkpoint']}):")
    input_lengths = token_lengths(tokenizer, [e["input_text"] for e in examples])
    target_lengths = token_lengths(tokenizer, [e["target_text"] for e in examples])
    _print_stats("input", length_stats(input_lengths, max_input_length), max_input_length)
    _print_stats("target", length_stats(target_lengths, max_target_length), max_target_length)

    if args.out is not None:
        out_path = args.out or default_output_path(config, dataset, args.split)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        write_jsonl(out_path, examples)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
