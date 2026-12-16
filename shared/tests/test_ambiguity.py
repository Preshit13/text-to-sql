"""Tests for shared/ambiguity.py and shared/eval_ambiguity.py. No network and no
model downloads: a word-overlap embedder stands in for the real one."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from common.interface import TextToSQLModel
from common.schema import parse_schema
from shared.ambiguity import (
    CandidateAmbiguityDetector,
    SchemaAmbiguityDetector,
    clarification_question,
    names_only,
    readable,
    schema_from_text,
)
from shared.eval_ambiguity import (
    Example,
    ambiqt_tables_entries,
    auc,
    best_threshold,
    build_examples,
    readings,
    right_pair,
)

DIM = 2048


class WordOverlapEmbedder:
    """Hashed bag of words, L2-normalized: cosine similarity ~ word overlap."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), DIM))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word.endswith("s") and len(word) > 3:  # singers -> singer
                    word = word[:-1]
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


# Two copies of the same table under synonym names: AmbiQT's table synonyms.
DUPLICATE_TABLES = schema_from_text(
    "concerts",
    "stadium : name , capacity | artist : singer_id , name , country , age"
    " | performer : singer_id , name , country , age",
)
# The original: one singer table.
ORIGINAL = schema_from_text(
    "concerts", "stadium : name , capacity | singer : singer_id , name , country , age"
)
QUESTION = "Show the name, country, and age of every singer."


@pytest.fixture
def detector():
    # With word overlap, the two duplicate tables score 5/6 (~0.83): they share
    # every word but their names.
    return SchemaAmbiguityDetector(WordOverlapEmbedder(), threshold=0.8)


# --- helpers ----------------------------------------------------------------


def test_schema_from_text_parses_ambiqt_format():
    schema = schema_from_text("x", " singer : singer_id , artist_name  | concert : year ")
    assert [t.name for t in schema.tables] == ["singer", "concert"]
    assert [c.name for c in schema.tables[0].columns] == ["singer_id", "artist_name"]
    assert schema.tables[0].columns[1].table == "singer"
    assert schema.foreign_keys == []


def test_names_only_drops_keys_and_lowercases():
    entry = {
        "db_id": "d",
        "table_names_original": ["Singer"],
        "column_names_original": [[-1, "*"], [0, "Singer_ID"], [0, "Name"]],
        "column_types": ["text", "number", "text"],
        "primary_keys": [1],
        "foreign_keys": [],
    }
    schema = names_only(parse_schema(entry))
    assert schema.tables[0].name == "singer"
    assert [c.name for c in schema.tables[0].columns] == ["singer_id", "name"]
    assert not any(c.is_primary_key for c in schema.tables[0].columns)
    assert schema.tables[0].primary_key == []


def test_readable_and_clarification_question():
    assert readable("singer.artist_name") == "artist name (in singer)"
    assert readable("singer_in_concert") == "singer in concert"
    assert clarification_question("artist", "performer") == 'Did you mean "artist" or "performer"?'
    assert clarification_question("singer_country.country", None) == (
        'Should the answer use "country (in singer country)"?'
    )


# --- schema detector -----------------------------------------------------------


def test_duplicate_tables_are_flagged_with_both_names(detector):
    result = detector.check(QUESTION, DUPLICATE_TABLES)
    assert result.ambiguous
    assert set(result.alternatives) == {"artist", "performer"}
    assert result.clarification == 'Did you mean "artist" or "performer"?'


def test_original_schema_is_not_flagged(detector):
    result = detector.check(QUESTION, ORIGINAL)
    assert not result.ambiguous
    assert result.clarification is None
    assert result.score < detector.check(QUESTION, DUPLICATE_TABLES).score


def test_shared_column_name_across_tables_is_not_a_duplicate(detector):
    # stadium.name and singer.name share a name, not a meaning.
    schema = schema_from_text("d", "stadium : name , capacity | singer : name , age")
    score, pair = detector.score("What are the names of singers and stadiums?", schema)
    assert score < detector.threshold


def test_id_columns_are_not_compared(detector):
    # Both tables repeat the key column; that alone must not count as ambiguity.
    schema = schema_from_text("d", "singer : singer_id , name | concert : singer_id , year")
    score, pair = detector.score("Which singer ids are there?", schema)
    assert pair is None or all("singer_id" not in item for item in pair)


def test_pairs_must_be_about_equally_relevant():
    # The question names "artist", so artist matches it better than its duplicate performer.
    schema = schema_from_text("d", "artist : name , country | performer : name , country")
    close = SchemaAmbiguityDetector(WordOverlapEmbedder(), threshold=0.0, margin=0.0)
    wide = SchemaAmbiguityDetector(WordOverlapEmbedder(), threshold=0.0, margin=1.0)
    question = "List every artist name"
    assert close.score(question, schema)[1] != ("artist", "performer")
    assert wide.score(question, schema)[1] == ("artist", "performer")


def test_embeddings_are_cached_across_questions(detector):
    detector.check(QUESTION, DUPLICATE_TABLES)
    calls_before = len(detector.embedder.calls)
    detector.check(QUESTION, DUPLICATE_TABLES)
    assert len(detector.embedder.calls) == calls_before


def test_schema_with_one_table_and_no_pairs():
    detector = SchemaAmbiguityDetector(WordOverlapEmbedder())
    result = detector.check("How many?", schema_from_text("d", "t : id"))
    assert not result.ambiguous
    assert result.alternatives is None


# --- candidate detector --------------------------------------------------------

COLUMN_SYNONYMS = schema_from_text("d", "singer : singer_id , artist_name , performer_name , age")


def test_candidates_using_the_same_items_are_not_ambiguous():
    detector = CandidateAmbiguityDetector()
    result = detector.check(COLUMN_SYNONYMS, [
        "SELECT artist_name FROM singer ORDER BY age",
        "SELECT artist_name FROM singer ORDER BY age DESC",
    ])
    assert not result.ambiguous
    assert result.score == 0.0


def test_candidates_using_synonym_columns_are_ambiguous():
    detector = CandidateAmbiguityDetector()
    result = detector.check(COLUMN_SYNONYMS, [
        "SELECT artist_name FROM singer",
        "SELECT performer_name FROM singer",
    ])
    assert result.ambiguous
    assert result.alternatives == ("singer.artist_name", "singer.performer_name")
    assert result.clarification == (
        'Did you mean "artist name (in singer)" or "performer name (in singer)"?'
    )


def test_candidate_that_adds_a_join_asks_about_the_extra_item():
    schema = schema_from_text("d", "singer : singer_id , name , country | singer_country : singer_id , country")
    result = CandidateAmbiguityDetector().check(schema, [
        "SELECT name FROM singer",
        "SELECT T1.name FROM singer AS T1 JOIN singer_country AS T2 ON T1.singer_id = T2.singer_id",
    ])
    assert result.ambiguous
    assert result.alternatives[1] is None
    assert result.alternatives[0].startswith("singer")


def test_unparsable_candidates_are_skipped():
    result = CandidateAmbiguityDetector().check(COLUMN_SYNONYMS, [
        "SELECT FROM WHERE (",
        "SELECT artist_name FROM singer",
        "SELECT performer_name FROM singer",
    ])
    assert result.ambiguous


def test_fewer_than_two_parsed_candidates_is_not_ambiguous():
    result = CandidateAmbiguityDetector().check(COLUMN_SYNONYMS, ["SELECT artist_name FROM singer"])
    assert not result.ambiguous


def test_threshold_on_share_of_differing_candidates():
    candidates = [
        "SELECT artist_name FROM singer",
        "SELECT artist_name FROM singer WHERE age > 1",
        "SELECT performer_name FROM singer",
    ]
    # Differing items: 2 of the 2 other candidates use something the first doesn't.
    assert CandidateAmbiguityDetector(top_n=3, threshold=0.5).check(COLUMN_SYNONYMS, candidates).score == 1.0
    same = ["SELECT artist_name FROM singer"] * 2 + ["SELECT performer_name FROM singer"]
    assert not CandidateAmbiguityDetector(top_n=3, threshold=0.75).check(COLUMN_SYNONYMS, same).ambiguous
    assert CandidateAmbiguityDetector(top_n=3, threshold=0.5).check(COLUMN_SYNONYMS, same).ambiguous


def test_top_n_must_be_at_least_two():
    with pytest.raises(ValueError):
        CandidateAmbiguityDetector(top_n=1)


class FakeModel(TextToSQLModel):
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def predict(self, question, db_id, evidence=None, num_candidates=1):
        self.calls.append((question, db_id, evidence, num_candidates))
        return self.outputs[:num_candidates]


def test_check_model_asks_the_model_for_top_n_candidates():
    model = FakeModel(["SELECT artist_name FROM singer", "SELECT performer_name FROM singer"])
    result = CandidateAmbiguityDetector(top_n=2).check_model(model, "Names?", "d", COLUMN_SYNONYMS)
    assert model.calls == [("Names?", "d", None, 2)]
    assert result.ambiguous


# --- evaluation helpers ----------------------------------------------------------


def test_auc():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.1], [0.9]) == 0.0
    assert auc([0.5], [0.5]) == 0.5


def test_best_threshold_balances_recall_and_false_positives():
    # Many positives: best F1 would flag everything (threshold 0.1).
    scores = [0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.2, 0.15]
    labels = [True, True, True, True, True, True, False, False]
    threshold = best_threshold(scores, labels)
    assert threshold > 0.2


def test_build_examples_adds_one_negative_per_question():
    spider = {"concerts": parse_schema({
        "db_id": "concerts",
        "table_names_original": ["Singer"],
        "column_names_original": [[-1, "*"], [0, "Name"]],
        "column_types": ["text", "text"],
        "primary_keys": [],
        "foreign_keys": [],
    })}
    row = {"db_id": "concerts", "question": "Names?", "schema_without_content": "artist : name | performer : name",
           "query1": "select name from artist", "query2": "select name from performer"}
    rows = [dict(row, kind="tbl-synonyms", id="a"), dict(row, kind="col-synonyms", id="b")]
    examples = build_examples(rows, spider, {("concerts", "Names?"): "spider_dev_7"})
    assert [(e.id, e.ambiguous) for e in examples] == [("a", True), ("spider_dev_7", False), ("b", True)]
    assert examples[1].schema.tables[0].name == "singer"


def test_readings_and_right_pair():
    example = Example(id="a", kind="tbl-synonyms", db_id="d", question="q", schema=DUPLICATE_TABLES,
                      gold_sqls=("select name from artist", "select name from performer"))
    first_only, second_only = readings(example)
    assert "artist" in first_only and "performer" in second_only
    from shared.ambiguity import AmbiguityResult

    assert right_pair(example, AmbiguityResult(True, 1.0, ("performer", "artist")))
    assert not right_pair(example, AmbiguityResult(True, 1.0, ("artist", "stadium")))
    assert not right_pair(example, AmbiguityResult(True, 1.0, ("artist", None)))


def test_ambiqt_tables_entries_load_as_schemas():
    row = {"id": "ambiqt_tbl-split_0", "schema_without_content": "singer : singer_id , name | singer_country : country"}
    entry = ambiqt_tables_entries([row])[0]
    schema = parse_schema(entry)
    assert schema.db_id == "ambiqt_tbl-split_0"
    assert [t.name for t in schema.tables] == ["singer", "singer_country"]
    assert [c.name for c in schema.tables[1].columns] == ["country"]


# ---------------------------------------------------------------------------
# Combined detector
# ---------------------------------------------------------------------------


def test_combine_flags_when_either_detector_flags():
    from shared.ambiguity import AmbiguityResult, combine

    schema_no = AmbiguityResult(False, 0.5)
    cand_yes = AmbiguityResult(True, 1.0, ("singer.name", "singer.artist_name"), "Did you mean ...?")
    merged = combine(schema_no, cand_yes, schema_threshold=0.8)
    assert merged.ambiguous and merged.alternatives == ("singer.name", "singer.artist_name")
    assert merged.score == 2.0   # 1.0 / 0.5, the larger normalised score
    assert not combine(schema_no, cand_yes, 0.8, rule="both").ambiguous
    assert not combine(schema_no, AmbiguityResult(False, 0.0), 0.8).ambiguous


def test_combine_prefers_the_schema_detector_pair():
    from shared.ambiguity import AmbiguityResult, combine

    schema_yes = AmbiguityResult(True, 0.9, ("artist", "performer"), 'Did you mean "artist" or "performer"?')
    cand_yes = AmbiguityResult(True, 1.0, ("singer.name", None), "?")
    merged = combine(schema_yes, cand_yes, 0.8)
    assert merged.alternatives == ("artist", "performer")
    assert merged.clarification == 'Did you mean "artist" or "performer"?'
    with pytest.raises(ValueError):
        combine(schema_yes, cand_yes, 0.8, rule="any")


def test_combined_detector_check_model():
    from shared.ambiguity import AmbiguityResult, CandidateAmbiguityDetector, CombinedAmbiguityDetector

    class FakeSchemaDetector:
        threshold = 0.8

        def check(self, question, schema, evidence=None):
            return AmbiguityResult(False, 0.1)

    class FakeModel:
        def predict(self, question, db_id, evidence=None, num_candidates=1):
            self.asked = num_candidates
            return ["SELECT artist_name FROM singer", "SELECT performer_name FROM singer"]

    model = FakeModel()
    combined = CombinedAmbiguityDetector(FakeSchemaDetector(), CandidateAmbiguityDetector(top_n=2))
    result = combined.check_model(model, "Names?", "d", COLUMN_SYNONYMS)
    assert model.asked == 2
    assert result.ambiguous   # the schema detector didn't flag it, the candidates did
    assert result.alternatives == ("singer.artist_name", "singer.performer_name")
