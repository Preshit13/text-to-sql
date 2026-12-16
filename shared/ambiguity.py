"""Ambiguity check: flag questions that fit more than one reading of the schema, and ask the user.

A question is ambiguous when the database offers two reasonable ways to answer
it, e.g. a schema with both ``artist`` and ``performer`` tables for "Show the
names of all singers". Instead of guessing, the system asks a clarifying
question such as ``Did you mean "artist" or "performer"?``.

Two detectors, both returning an :class:`AmbiguityResult`:

* :class:`SchemaAmbiguityDetector` needs no text-to-SQL model. It looks for two
  near-duplicate tables or columns that both match the question about equally
  well. It works for duplicated tables, split tables, and precomputed
  aggregate tables, but not for column synonyms (``surname`` vs
  ``family_name``), whose names an embedding model does not see as similar.
* :class:`CandidateAmbiguityDetector` works with any :class:`TextToSQLModel`.
  It flags a question when the model's top SQL candidates use different
  tables or columns, and asks about the difference.

Typical use::

    from common.schema import load_schemas
    from shared.ambiguity import SchemaAmbiguityDetector
    from shared.retrieval import SentenceTransformerEmbedder

    detector = SchemaAmbiguityDetector(SentenceTransformerEmbedder())
    schema = load_schemas("data/spider/tables.json")["concert_singer"]
    result = detector.check("Show the names of all singers.", schema)
    if result.ambiguous:
        print(result.clarification)

Evaluated on AmbiQT with ``python -m shared.eval_ambiguity`` (see shared/README.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from approach3_linking.labels import extract_links
from common.interface import TextToSQLModel
from common.schema import Column, Schema, Table
from shared.retrieval import Embedder, query_text, table_text

# Threshold on the schema detector's score with all-MiniLM-L6-v2, tuned on AmbiQT
# train for the best recall minus false positive rate (0.846, rounded).
# Re-tune with python -m shared.eval_ambiguity --detector schema when the
# embedding model or the detector changes.
DEFAULT_SCHEMA_THRESHOLD = 0.84

# Key-like columns (singer_id, id) are left out of the column comparison: every
# table that joins to another repeats them, so they would always look duplicated.
ID_COLUMN = re.compile(r"(^|_)id$", re.IGNORECASE)


@dataclass
class AmbiguityResult:
    """What a detector found for one question.

    Attributes:
        ambiguous: True if the question should be clarified before answering.
        score: The detector's ambiguity score; higher means more ambiguous.
        alternatives: The two competing schema items, as ``"table"`` or
            ``"table.column"``. The second one is None when a candidate adds
            items to another candidate (e.g. a join) instead of swapping them.
            None when nothing competes.
        clarification: The question to ask the user, or None if not ambiguous.
    """

    ambiguous: bool
    score: float
    alternatives: tuple[str, str | None] | None = None
    clarification: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def words(name: str) -> str:
    """``singer_in_concert`` -> ``singer in concert``."""
    return " ".join(name.replace("_", " ").split())


def readable(item: str) -> str:
    """Show a schema item to a user: ``singer.artist_name`` -> ``artist name (in singer)``."""
    if "." in item:
        table, column = item.split(".", 1)
        return f"{words(column)} (in {words(table)})"
    return words(item)


def clarification_question(first: str, second: str | None) -> str:
    """The question to ask the user about two competing schema items."""
    if second is None:
        return f'Should the answer use "{readable(first)}"?'
    return f'Did you mean "{readable(first)}" or "{readable(second)}"?'


def schema_from_text(db_id: str, text: str) -> Schema:
    """Parse a names-only schema string such as AmbiQT's ``schema_without_content``.

    The format is ``table : column , column | table : column``. There are no
    types or keys, so columns get type ``"text"`` and no key flags.
    """
    tables = []
    for segment in text.split("|"):
        if ":" not in segment:
            continue
        name, columns = segment.split(":", 1)
        table = Table(name=name.strip())
        for column in columns.split(","):
            if column.strip():
                table.columns.append(Column(name=column.strip(), type="text", table=table.name))
        tables.append(table)
    return Schema(db_id=db_id, tables=tables)


def names_only(schema: Schema, lowercase: bool = True) -> Schema:
    """A copy of ``schema`` with only table and column names, like AmbiQT's schemas.

    Use it to compare detectors fairly on schemas with and without keys.
    """

    def fmt(name: str) -> str:
        return name.lower() if lowercase else name

    tables = []
    for table in schema.tables:
        copy = Table(name=fmt(table.name))
        copy.columns = [Column(name=fmt(c.name), type="text", table=copy.name) for c in table.columns]
        tables.append(copy)
    return Schema(db_id=schema.db_id, tables=tables)


# ---------------------------------------------------------------------------
# Schema detector
# ---------------------------------------------------------------------------


class SchemaAmbiguityDetector:
    """Flags near-duplicate tables or columns that both match the question.

    For tables and for columns separately: the ``top_k`` items most similar to
    the question are kept, and every pair of them whose similarity to the
    question is within ``margin`` of each other is compared. The pair's score
    is how similar the two items are to each other (tables as ``"name:
    columns"``, columns by name). The question's score is the best pair score,
    and it is ambiguous if that is at least ``threshold``.

    Args:
        embedder: Anything with ``encode(texts) -> L2-normalized vectors``,
            e.g. :class:`shared.retrieval.SentenceTransformerEmbedder`.
        threshold: Score at or above which a question is flagged.
        margin: How close two items' similarity to the question must be.
        top_k: How many of the most relevant tables (and columns) to compare.
    """

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = DEFAULT_SCHEMA_THRESHOLD,
        margin: float = 0.1,
        top_k: int = 4,
    ):
        self.embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self.top_k = top_k
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts, reusing vectors of texts seen before."""
        missing = sorted({t for t in texts if t not in self._cache})
        if missing:
            for text, vector in zip(missing, self.embedder.encode(missing)):
                self._cache[text] = np.asarray(vector)
        return np.stack([self._cache[t] for t in texts])

    def _best_pair(
        self,
        names: list[str],
        relevance_texts: list[str],
        pair_texts: list[str],
        question: np.ndarray,
        cross_texts: list[str] | None = None,
        groups: list[str] | None = None,
    ) -> tuple[float, tuple[str, str] | None]:
        """Best-scoring pair among the top_k items most relevant to the question.

        Two items are compared by ``pair_texts``, or by ``cross_texts`` when
        ``groups`` says they belong to different groups (columns of different
        tables).
        """
        if len(names) < 2:
            return 0.0, None
        relevance = self._encode(relevance_texts) @ question
        top = list(np.argsort(-relevance, kind="stable")[: self.top_k])
        vectors = self._encode([pair_texts[i] for i in top])
        cross = self._encode([cross_texts[i] for i in top]) if cross_texts else vectors
        best, pair = 0.0, None
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                if relevance[top[b]] < relevance[top[a]] - self.margin:
                    continue
                if groups is not None and groups[top[a]] != groups[top[b]]:
                    similarity = float(cross[a] @ cross[b])
                else:
                    similarity = float(vectors[a] @ vectors[b])
                if similarity > best:
                    best, pair = similarity, (names[top[a]], names[top[b]])
        return best, pair

    def score(
        self, question: str, schema: Schema, evidence: str | None = None
    ) -> tuple[float, tuple[str, str] | None]:
        """The ambiguity score and the competing pair (None if there is none)."""
        q = self._encode([query_text(question, evidence)])[0]

        tables = schema.tables
        table_score, table_pair = self._best_pair(
            [t.name for t in tables],
            [table_text(t) for t in tables],
            [table_text(t) for t in tables],
            q,
        )

        # Columns of the same table are compared by name. Columns of different
        # tables are compared with their table ("stadium name" vs "artist name"),
        # so a name that many tables share doesn't look like a duplicate, while a
        # split-off copy still does ("singer country" vs "singer country country").
        columns = [(t, c) for t in tables for c in t.columns if not ID_COLUMN.search(c.name)]
        with_table = [f"{words(t.name)} {words(c.name)}" for t, c in columns]
        column_score, column_pair = self._best_pair(
            [f"{t.name}.{c.name}" for t, c in columns],
            with_table,
            [words(c.name) for _, c in columns],
            q,
            cross_texts=with_table,
            groups=[t.name for t, _ in columns],
        )

        if column_score > table_score:
            return column_score, column_pair
        return table_score, table_pair

    def check(self, question: str, schema: Schema, evidence: str | None = None) -> AmbiguityResult:
        """Score the question and, if it is ambiguous, write the clarifying question."""
        score, pair = self.score(question, schema, evidence)
        ambiguous = pair is not None and score >= self.threshold
        return AmbiguityResult(
            ambiguous=ambiguous,
            score=score,
            alternatives=pair,
            clarification=clarification_question(*pair) if ambiguous else None,
        )


# ---------------------------------------------------------------------------
# Candidate detector
# ---------------------------------------------------------------------------


def _items(sql: str, schema: Schema) -> frozenset[str] | None:
    """Tables and ``table.column`` items a query uses, or None if it can't be parsed."""
    try:
        links = extract_links(sql, schema)
    except ValueError:
        return None
    return frozenset(links.tables) | frozenset(f"{t}.{c}" for t, c in links.columns)


def _pick(items: set[str]) -> str:
    """The item to ask about: a column if there is one (more specific), else a table."""
    columns = sorted(i for i in items if "." in i)
    return columns[0] if columns else sorted(items)[0]


class CandidateAmbiguityDetector:
    """Flags a question when the model's top SQL candidates read the schema differently.

    Each candidate is reduced to the set of tables and columns it uses
    (:func:`approach3_linking.labels.extract_links`). Candidates that can't be
    parsed are skipped. The score is the share of the first ``top_n`` parsed
    candidates whose set differs from the first one, and the question is
    ambiguous if the score is at least ``threshold``.

    Args:
        top_n: How many candidates to compare, best first.
        threshold: Share of differing candidates needed to flag a question.
    """

    def __init__(self, top_n: int = 2, threshold: float = 0.5):
        if top_n < 2:
            raise ValueError("top_n must be at least 2")
        self.top_n = top_n
        self.threshold = threshold

    def check(self, schema: Schema, candidates: Sequence[str]) -> AmbiguityResult:
        """Compare SQL candidates (best first) for one question on ``schema``."""
        parsed = [items for items in (_items(sql, schema) for sql in candidates) if items is not None]
        parsed = parsed[: self.top_n]
        if len(parsed) < 2:
            return AmbiguityResult(ambiguous=False, score=0.0)

        first = parsed[0]
        differing = [items for items in parsed[1:] if items != first]
        score = len(differing) / (len(parsed) - 1)
        if not differing or score < self.threshold:
            return AmbiguityResult(ambiguous=False, score=score)

        other = differing[0]
        only_first, only_other = set(first - other), set(other - first)
        if only_first and only_other:
            pair = (_pick(only_first), _pick(only_other))
        else:
            # One candidate adds items (e.g. a join) to the other.
            pair = (_pick(only_first or only_other), None)
        return AmbiguityResult(
            ambiguous=True, score=score, alternatives=pair, clarification=clarification_question(*pair)
        )

    def check_model(
        self,
        model: TextToSQLModel,
        question: str,
        db_id: str,
        schema: Schema,
        evidence: str | None = None,
    ) -> AmbiguityResult:
        """Ask ``model`` for ``top_n`` candidates and compare them."""
        candidates = model.predict(question, db_id, evidence=evidence, num_candidates=self.top_n)
        return self.check(schema, candidates)


# ---------------------------------------------------------------------------
# Both detectors together
# ---------------------------------------------------------------------------


def combine(
    schema_result: AmbiguityResult,
    candidate_result: AmbiguityResult,
    schema_threshold: float,
    candidate_threshold: float = 0.5,
    rule: str = "either",
) -> AmbiguityResult:
    """Merge the two detectors' results for one question.

    The detectors catch different cases (the schema detector table-level ambiguity, the
    candidate detector column synonyms), so by default a question is flagged when *either*
    flags it; ``rule="both"`` flags only when both do. Each score is divided by its
    detector's threshold, so 1.0 means "at the threshold" on both scales, and the combined
    score is the larger one (the smaller one for ``"both"``). The alternatives and the
    clarifying question come from the schema detector when it flagged the question, since
    it names the right pair far more often, otherwise from the candidate detector.
    """
    if rule not in ("either", "both"):
        raise ValueError("rule must be 'either' or 'both'")
    scores = (schema_result.score / schema_threshold, candidate_result.score / candidate_threshold)
    if rule == "either":
        ambiguous, score = schema_result.ambiguous or candidate_result.ambiguous, max(scores)
    else:
        ambiguous, score = schema_result.ambiguous and candidate_result.ambiguous, min(scores)
    if not ambiguous:
        return AmbiguityResult(ambiguous=False, score=score)
    source = schema_result if schema_result.ambiguous else candidate_result
    return AmbiguityResult(ambiguous=True, score=score, alternatives=source.alternatives,
                           clarification=source.clarification)


class CombinedAmbiguityDetector:
    """Runs a :class:`SchemaAmbiguityDetector` and a :class:`CandidateAmbiguityDetector` and
    merges their results with :func:`combine`."""

    def __init__(self, schema_detector: SchemaAmbiguityDetector, candidate_detector: CandidateAmbiguityDetector,
                 rule: str = "either"):
        self.schema_detector = schema_detector
        self.candidate_detector = candidate_detector
        self.rule = rule

    def check(self, question: str, schema: Schema, candidates: Sequence[str],
              evidence: str | None = None) -> AmbiguityResult:
        return combine(self.schema_detector.check(question, schema, evidence),
                       self.candidate_detector.check(schema, candidates),
                       self.schema_detector.threshold, self.candidate_detector.threshold, self.rule)

    def check_model(self, model: TextToSQLModel, question: str, db_id: str, schema: Schema,
                    evidence: str | None = None) -> AmbiguityResult:
        """Ask ``model`` for the candidate detector's ``top_n`` candidates, then check both ways."""
        candidates = model.predict(question, db_id, evidence=evidence, num_candidates=self.candidate_detector.top_n)
        return self.check(question, schema, candidates, evidence)
