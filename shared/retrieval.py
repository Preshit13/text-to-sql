"""Retrieval: relevant tables for a question, and similar training examples.

Two retrievers, both built on a sentence embedding model:

* :class:`TableRetriever` picks the tables of a database that a question most
  likely needs, so the serialized schema is shorter. Many BIRD inputs (and
  about 2% of Spider train) are longer than T5's 512-token input limit when
  the full schema is used.
* :class:`ExampleRetriever` finds the training questions most similar to a
  question, with their gold SQL, to use as few-shot examples.

Typical use::

    from common import paths
    from common.schema import serialize_schema
    from shared.retrieval import SentenceTransformerEmbedder, TableRetriever

    embedder = SentenceTransformerEmbedder()
    retriever = TableRetriever(paths.tables_json("spider", "dev"), embedder)
    selection = retriever.retrieve("How many singers do we have?", "concert_singer", top_k=2)
    selection.subset   # {'singer': None, 'singer_in_concert': None}
    schema_text = serialize_schema(retriever.schemas["concert_singer"], subset=selection.subset)

The embedder is any object with an ``encode(texts) -> array`` method that
returns one L2-normalized vector per text, so tests can use a small fake
embedder instead of downloading a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from common.schema import Schema, Table, load_schemas, serialize_schema

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """Anything that turns texts into L2-normalized vectors, one row per text."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """A sentence-transformers model behind the :class:`Embedder` interface.

    The model is loaded on the first call to :meth:`encode`, so creating the
    embedder is cheap. Models are cached under ``HF_HOME``.

    Args:
        model_name: Hugging Face model id of a sentence-transformers model.
        batch_size: Texts per forward pass.
        device: ``"cpu"``, ``"cuda"``, ... or None to let sentence-transformers choose.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = 64,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def table_text(table: Table) -> str:
    """The text embedded for one table: ``"table name: column one, column two"``.

    Underscores become spaces so the embedding model sees words
    (``singer_in_concert`` -> ``singer in concert``).
    """

    def words(name: str) -> str:
        return " ".join(name.replace("_", " ").split())

    return f"{words(table.name)}: {', '.join(words(c.name) for c in table.columns)}"


def query_text(question: str, evidence: str | None = None) -> str:
    """The text embedded for a question: the question, then the evidence if any."""
    if evidence is not None and evidence.strip():
        return f"{question.strip()} {evidence.strip()}"
    return question.strip()


@dataclass
class TableSelection:
    """Result of :meth:`TableRetriever.retrieve`.

    Attributes:
        subset: The selected tables as ``{table_name: None}`` (all columns), in
            schema order. Pass it to ``serialize_schema(..., subset=subset)``.
        scores: Similarity of every table in the database to the question,
            in schema order (higher is more relevant).
        bridges: Tables added only because they join two selected tables
            through foreign keys. They are also in ``subset``.
    """

    subset: dict[str, None]
    scores: dict[str, float]
    bridges: list[str] = field(default_factory=list)

    @property
    def tables(self) -> list[str]:
        """The selected table names, in schema order."""
        return list(self.subset)


def count_tokens(tokenizer: Any, text: str, special_tokens: bool = False) -> int:
    """Number of tokens in ``text``.

    Without ``special_tokens`` (the default) the EOS token is not counted;
    with it, the count is the model input length (T5 appends EOS).

    Works with any Hugging Face tokenizer, or any callable that takes
    ``(text, add_special_tokens=...)`` and returns a dict with ``input_ids``.
    """
    return len(tokenizer(text, add_special_tokens=special_tokens)["input_ids"])


class TableRetriever:
    """Rank the tables of a database by similarity to a question and keep the best.

    Each table is embedded once, as ``table name: column names`` (see
    :func:`table_text`). Table embeddings are computed the first time a
    database is used and then cached in memory.

    Args:
        tables_json_path: The split's tables.json (``common.paths.tables_json``),
            or schemas already loaded with ``common.schema.load_schemas``.
        embedder: See :class:`Embedder`.
    """

    def __init__(self, tables_json_path: str | Path | Mapping[str, Schema], embedder: Embedder):
        if isinstance(tables_json_path, Mapping):
            self.schemas: dict[str, Schema] = dict(tables_json_path)
        else:
            self.schemas = load_schemas(tables_json_path)
        self.embedder = embedder
        self._table_vectors: dict[str, np.ndarray] = {}
        # (db_id, tables, serialize options, tokenizer id) -> token count
        self._token_cache: dict[tuple, int] = {}
        # (db_id, tables, serialize options) -> serialized schema text
        self._text_cache: dict[tuple, str] = {}

    # -- scoring ------------------------------------------------------------

    def table_vectors(self, db_id: str) -> np.ndarray:
        """Embeddings of the tables of ``db_id``, one row per table in schema order."""
        if db_id not in self._table_vectors:
            schema = self._schema(db_id)
            texts = [table_text(table) for table in schema.tables]
            self._table_vectors[db_id] = np.asarray(self.embedder.encode(texts))
        return self._table_vectors[db_id]

    def score_tables(
        self, question: str, db_id: str, evidence: str | None = None
    ) -> dict[str, float]:
        """Cosine similarity of each table to the question (plus evidence), in schema order."""
        schema = self._schema(db_id)
        tables = self.table_vectors(db_id)
        query = np.asarray(self.embedder.encode([query_text(question, evidence)]))[0]
        similarities = tables @ query
        return {t.name: float(s) for t, s in zip(schema.tables, similarities)}

    def score_tables_batch(
        self, queries: Sequence[tuple[str, str, str | None]]
    ) -> list[dict[str, float]]:
        """:meth:`score_tables` for many ``(question, db_id, evidence)`` at once.

        All query texts go to the embedder in one call, which is much faster
        than one call per question when building a whole training set.
        """
        if not queries:
            return []
        vectors = np.asarray(self.embedder.encode([query_text(q, e) for q, _, e in queries]))
        results = []
        for (_, db_id, _), query in zip(queries, vectors):
            schema = self._schema(db_id)
            similarities = self.table_vectors(db_id) @ query
            results.append({t.name: float(s) for t, s in zip(schema.tables, similarities)})
        return results

    def schema_text(
        self, db_id: str, tables: Iterable[str], serialize_options: Mapping[str, Any] | None = None
    ) -> str:
        """``serialize_schema`` of ``db_id`` restricted to ``tables``, cached."""
        options = dict(serialize_options or {})
        names = frozenset(tables)
        key = (db_id, names, tuple(sorted(options.items())))
        if key not in self._text_cache:
            self._text_cache[key] = serialize_schema(
                self._schema(db_id), subset={n: None for n in names}, **options
            )
        return self._text_cache[key]

    # -- selection ----------------------------------------------------------

    def retrieve(
        self,
        question: str,
        db_id: str,
        evidence: str | None = None,
        top_k: int | None = None,
        token_budget: int | None = None,
        tokenizer: Any = None,
        expand_foreign_keys: bool = True,
        serialize_options: Mapping[str, Any] | None = None,
        max_input_tokens: int | None = None,
        build_input: Callable[[str], str] | None = None,
    ) -> TableSelection:
        """Select the tables of ``db_id`` that ``question`` most likely needs.

        Three modes, chosen by the arguments:

        * ``top_k``: the ``top_k`` highest-scoring tables.
        * ``token_budget`` (fixed budget): tables in score order while the
          serialized *schema* stays within ``token_budget`` tokens.
        * ``max_input_tokens`` + ``build_input`` (adaptive budget): tables in
          score order while the *full model input* built from the schema
          stays within ``max_input_tokens``. If the full schema already fits,
          every table is kept.

        In the budget modes, adding stops at the first table that doesn't
        fit, and the top table is always kept, even if it alone is too long.
        With no mode, every table is kept.

        Args:
            question: The natural-language question.
            db_id: The database to select tables from.
            evidence: BIRD's evidence text; added to the query when present.
            top_k: Consider only the ``top_k`` highest-scoring tables. Can be
                combined with ``token_budget``.
            token_budget: Schema token budget (no special tokens). Requires
                ``tokenizer``.
            tokenizer: Counts tokens for ``token_budget`` and ``max_input_tokens``.
            expand_foreign_keys: Also add tables that directly join two
                selected tables through foreign keys (bridge tables such as
                ``singer_in_concert``), in score order. With a budget, a
                bridge is added only if the input still fits.
            serialize_options: Keyword arguments for ``serialize_schema``
                (e.g. ``include_types``), used to build the schema text that
                is measured. They should match how the caller serializes it.
            max_input_tokens: Adaptive budget: the model's input limit, counted
                with special tokens (e.g. 512 for T5, EOS included). Requires
                ``tokenizer`` and ``build_input``. Not combinable with
                ``top_k`` or ``token_budget``.
            build_input: Adaptive budget: turns a serialized schema into the
                full model input, e.g.
                ``lambda s: format_input(question, db_id, s, evidence)``.

        Returns:
            A :class:`TableSelection` whose ``subset`` is in schema order.
        """
        _check_mode(top_k, token_budget, tokenizer, max_input_tokens, build_input)
        scores = self.score_tables(question, db_id, evidence)
        return self.select(
            db_id, scores, top_k, token_budget, tokenizer, expand_foreign_keys, serialize_options,
            max_input_tokens, build_input,
        )

    def select(
        self,
        db_id: str,
        scores: Mapping[str, float],
        top_k: int | None = None,
        token_budget: int | None = None,
        tokenizer: Any = None,
        expand_foreign_keys: bool = True,
        serialize_options: Mapping[str, Any] | None = None,
        max_input_tokens: int | None = None,
        build_input: Callable[[str], str] | None = None,
    ) -> TableSelection:
        """The selection step of :meth:`retrieve`, from precomputed ``scores``.

        Lets a caller score a question once and try several settings.
        """
        _check_mode(top_k, token_budget, tokenizer, max_input_tokens, build_input)
        schema = self._schema(db_id)
        options = dict(serialize_options or {})
        order = {t.name: i for i, t in enumerate(schema.tables)}
        # Highest score first; ties broken by schema order, so results are deterministic.
        ranked = sorted(schema.tables, key=lambda t: (-scores[t.name], order[t.name]))
        candidates = [t.name for t in ranked]
        if top_k is not None:
            candidates = candidates[:top_k]

        def fits(names: Iterable[str]) -> bool:
            if max_input_tokens is not None:
                text = build_input(self.schema_text(db_id, names, options))
                return count_tokens(tokenizer, text, special_tokens=True) <= max_input_tokens
            if token_budget is not None:
                return self._schema_tokens(schema, names, tokenizer, options) <= token_budget
            return True

        if max_input_tokens is not None and fits(candidates):
            # Adaptive mode and the whole schema fits: nothing to remove.
            return TableSelection(
                subset={t.name: None for t in schema.tables},
                scores={t.name: scores[t.name] for t in schema.tables},
            )

        selected: list[str] = []
        for name in candidates:
            if not selected or fits(selected + [name]):
                selected.append(name)
            else:
                break

        bridges: list[str] = []
        if expand_foreign_keys:
            neighbors = _fk_neighbors(schema)
            for table in ranked:
                name = table.name
                if name in selected:
                    continue
                linked = neighbors.get(name, set()) & set(selected)
                if len(linked) >= 2 and fits(selected + [name]):
                    selected.append(name)
                    bridges.append(name)

        chosen = set(selected)
        return TableSelection(
            subset={t.name: None for t in schema.tables if t.name in chosen},
            scores={t.name: scores[t.name] for t in schema.tables},
            bridges=[t.name for t in schema.tables if t.name in set(bridges)],
        )

    # -- helpers ------------------------------------------------------------

    def _schema(self, db_id: str) -> Schema:
        try:
            return self.schemas[db_id]
        except KeyError:
            raise KeyError(f"db_id {db_id!r} is not in this tables.json") from None

    def _schema_tokens(
        self, schema: Schema, names: Iterable[str], tokenizer: Any, options: Mapping[str, Any]
    ) -> int:
        """Token count of the schema serialized with only ``names``, cached."""
        tables = frozenset(names)
        key = (schema.db_id, tables, tuple(sorted(options.items())), id(tokenizer))
        if key not in self._token_cache:
            text = self.schema_text(schema.db_id, tables, options)
            self._token_cache[key] = count_tokens(tokenizer, text)
        return self._token_cache[key]


def _check_mode(top_k, token_budget, tokenizer, max_input_tokens, build_input) -> None:
    """Reject argument combinations that don't make a valid selection mode."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if token_budget is not None and tokenizer is None:
        raise ValueError("token_budget requires a tokenizer")
    if max_input_tokens is not None:
        if tokenizer is None or build_input is None:
            raise ValueError("max_input_tokens requires a tokenizer and build_input")
        if top_k is not None or token_budget is not None:
            raise ValueError("max_input_tokens (adaptive) can't be combined with top_k or token_budget")


def _fk_neighbors(schema: Schema) -> dict[str, set[str]]:
    """Table name -> the other tables it shares a foreign key with (either direction)."""
    neighbors: dict[str, set[str]] = {}
    canonical = {t.name.lower(): t.name for t in schema.tables}
    for fk in schema.foreign_keys:
        a = canonical.get(fk.from_table.lower())
        b = canonical.get(fk.to_table.lower())
        if a is None or b is None or a == b:
            continue
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    return neighbors


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------


class ExampleRetriever:
    """Find the training questions most similar to a question.

    All questions are embedded once, when the retriever is created.

    Args:
        rows: Shared-format rows (``common.io_utils.read_jsonl``), each with
            at least ``id``, ``db_id``, ``question``, and ``gold_sql``.
        embedder: See :class:`Embedder`.
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]], embedder: Embedder):
        self.rows = list(rows)
        self.embedder = embedder
        if self.rows:
            self.vectors = np.asarray(embedder.encode([r["question"] for r in self.rows]))
        else:
            self.vectors = np.zeros((0, 0))

    def similar(
        self,
        question: str,
        n: int,
        exclude_ids: Iterable[str] = (),
        exclude_db_ids: Iterable[str] = (),
        query_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """The ``n`` training rows most similar to ``question``, most similar first.

        Args:
            question: The question to find examples for.
            n: How many examples to return (fewer if not enough rows remain).
            exclude_ids: Row ids never to return.
            exclude_db_ids: Databases whose rows are never returned, e.g. the
                query's own database, to imitate the cross-database setting.
            query_id: The id of the question itself, if it is in ``rows``. It
                is never returned (same as adding it to ``exclude_ids``).

        Returns:
            Dicts with ``id``, ``db_id``, ``question``, ``gold_sql``,
            ``evidence`` (None if the row has none), and ``score``.
        """
        if n <= 0 or not self.rows:
            return []
        excluded_ids = set(exclude_ids)
        if query_id is not None:
            excluded_ids.add(query_id)
        excluded_dbs = set(exclude_db_ids)

        query = np.asarray(self.embedder.encode([question]))[0]
        similarities = self.vectors @ query
        # Stable sort: ties keep file order, so results are deterministic.
        order = np.argsort(-similarities, kind="stable")

        results = []
        for index in order:
            row = self.rows[int(index)]
            if row["id"] in excluded_ids or row["db_id"] in excluded_dbs:
                continue
            results.append(
                {
                    "id": row["id"],
                    "db_id": row["db_id"],
                    "question": row["question"],
                    "gold_sql": row["gold_sql"],
                    "evidence": row.get("evidence"),
                    "score": float(similarities[index]),
                }
            )
            if len(results) == n:
                break
        return results
