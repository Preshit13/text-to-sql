"""Tests for shared/retrieval.py. No network and no model downloads: a fake
word-overlap embedder and a whitespace tokenizer stand in for the real ones."""

import hashlib
import json
import re

import numpy as np
import pytest

from common.schema import parse_schema, serialize_schema
from shared.retrieval import ExampleRetriever, TableRetriever, query_text, table_text

DIM = 2048


class WordOverlapEmbedder:
    """Hashed bag of words, L2-normalized: cosine similarity ~ word overlap.

    Uses md5 rather than hash() so vectors are the same in every run.
    Records every call, so tests can check what was embedded and how often.
    """

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), DIM))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word.endswith("s") and len(word) > 3:  # students -> student
                    word = word[:-1]
                index = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
                vectors[row, index] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


class WhitespaceTokenizer:
    """One token per whitespace-separated piece, in the Hugging Face call style."""

    def __call__(self, text, add_special_tokens=False):
        ids = list(range(len(text.split())))
        return {"input_ids": ids + [1] if add_special_tokens else ids}


def _column(table_index, name):
    return [table_index, name]


# school: student, course, enrollment (bridge between student and course), teacher, building
SCHOOL = {
    "db_id": "school",
    "table_names_original": ["student", "course", "enrollment", "teacher", "building"],
    "column_names_original": [
        [-1, "*"],
        _column(0, "student_id"), _column(0, "name"), _column(0, "age"),         # 1-3
        _column(1, "course_id"), _column(1, "title"), _column(1, "credits"),     # 4-6
        _column(2, "student_id"), _column(2, "course_id"), _column(2, "grade"),  # 7-9
        _column(3, "teacher_id"), _column(3, "salary"), _column(3, "office"),    # 10-12
        _column(4, "building_id"), _column(4, "address"), _column(4, "floors"),  # 13-15
    ],
    "column_types": ["text"] + ["number"] * 15,
    "primary_keys": [1, 4, [7, 8], 10, 13],
    "foreign_keys": [[7, 1], [8, 4]],
}
OTHER = {
    "db_id": "zoo",
    "table_names_original": ["animal", "keeper"],
    "column_names_original": [[-1, "*"], _column(0, "animal_id"), _column(0, "species"),
                              _column(1, "keeper_id"), _column(1, "name")],
    "column_types": ["text"] * 5,
    "primary_keys": [1, 3],
    "foreign_keys": [],
}


@pytest.fixture
def tables_json(tmp_path):
    path = tmp_path / "tables.json"
    path.write_text(json.dumps([SCHOOL, OTHER]), encoding="utf-8")
    return path


@pytest.fixture
def embedder():
    return WordOverlapEmbedder()


@pytest.fixture
def retriever(tables_json, embedder):
    return TableRetriever(tables_json, embedder)


def schema_tokens(retriever, subset):
    return len(serialize_schema(retriever.schemas["school"], subset=subset).split())


# ---------------------------------------------------------------------------
# TableRetriever
# ---------------------------------------------------------------------------


def test_table_text_replaces_underscores():
    table = parse_schema(SCHOOL).tables[2]
    assert table_text(table) == "enrollment: student id, course id, grade"


def test_top_k_keeps_the_highest_scoring_tables(retriever):
    selection = retriever.retrieve(
        "What is the salary and office of each teacher?", "school",
        top_k=1, expand_foreign_keys=False,
    )
    assert selection.tables == ["teacher"]
    assert max(selection.scores, key=selection.scores.get) == "teacher"
    assert set(selection.scores) == {"student", "course", "enrollment", "teacher", "building"}


def test_top_k_two(retriever):
    selection = retriever.retrieve(
        "Address of the building and salary of the teacher", "school",
        top_k=2, expand_foreign_keys=False,
    )
    assert set(selection.tables) == {"teacher", "building"}


def test_no_limit_keeps_every_table(retriever):
    selection = retriever.retrieve("anything", "school", expand_foreign_keys=False)
    assert selection.tables == ["student", "course", "enrollment", "teacher", "building"]


def test_output_is_in_schema_order(retriever):
    # building scores highest, then teacher, but the subset follows the schema.
    selection = retriever.retrieve(
        "building address floors and teacher", "school", top_k=2, expand_foreign_keys=False
    )
    ranked = sorted(selection.scores, key=selection.scores.get, reverse=True)
    assert ranked[:2] == ["building", "teacher"]
    assert list(selection.subset) == ["teacher", "building"]
    assert all(value is None for value in selection.subset.values())
    assert list(selection.scores) == ["student", "course", "enrollment", "teacher", "building"]


def test_subset_works_with_serialize_schema(retriever):
    selection = retriever.retrieve(
        "teacher salary", "school", top_k=1, expand_foreign_keys=False
    )
    text = serialize_schema(retriever.schemas["school"], subset=selection.subset)
    assert text == "teacher: teacher_id, salary, office"


def test_budget_never_exceeds_the_budget(retriever):
    tokenizer = WhitespaceTokenizer()
    question = "student name age course title teacher salary building address"
    for budget in range(4, 40):
        selection = retriever.retrieve(
            question, "school", token_budget=budget, tokenizer=tokenizer
        )
        used = schema_tokens(retriever, selection.subset)
        # The top table is always kept, even when it alone is over budget.
        assert used <= budget or len(selection.tables) == 1


def test_budget_keeps_at_least_the_top_table(retriever):
    selection = retriever.retrieve(
        "teacher salary office", "school", token_budget=1, tokenizer=WhitespaceTokenizer()
    )
    assert selection.tables == ["teacher"]


def test_budget_adds_tables_in_score_order(retriever):
    tokenizer = WhitespaceTokenizer()
    question = "teacher salary office building address"
    one = schema_tokens(retriever, {"teacher": None})
    two = schema_tokens(retriever, {"teacher": None, "building": None})
    assert retriever.retrieve(question, "school", token_budget=two - 1, tokenizer=tokenizer,
                              expand_foreign_keys=False).tables == ["teacher"]
    assert retriever.retrieve(question, "school", token_budget=two, tokenizer=tokenizer,
                              expand_foreign_keys=False).tables == ["teacher", "building"]
    assert one < two


def test_budget_requires_tokenizer(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("q", "school", token_budget=100)


def test_foreign_key_bridge_is_added(retriever):
    question = "names of students taking the course with title Databases"
    without = retriever.retrieve(question, "school", top_k=2, expand_foreign_keys=False)
    assert set(without.tables) == {"student", "course"}

    selection = retriever.retrieve(question, "school", top_k=2)
    assert selection.tables == ["student", "course", "enrollment"]
    assert selection.bridges == ["enrollment"]


def test_bridge_needs_two_selected_tables(retriever):
    # Only student is selected: enrollment touches it but connects nothing.
    selection = retriever.retrieve("student name age", "school", top_k=1)
    assert selection.tables == ["student"]
    assert selection.bridges == []


def test_bridge_respects_the_budget(retriever):
    tokenizer = WhitespaceTokenizer()
    question = "names of students taking the course with title Databases"
    pair = schema_tokens(retriever, {"student": None, "course": None})
    with_bridge = schema_tokens(retriever, {"student": None, "course": None, "enrollment": None})

    tight = retriever.retrieve(question, "school", top_k=2, token_budget=pair, tokenizer=tokenizer)
    assert tight.tables == ["student", "course"]

    roomy = retriever.retrieve(question, "school", top_k=2, token_budget=with_bridge,
                               tokenizer=tokenizer)
    assert roomy.tables == ["student", "course", "enrollment"]


def test_evidence_is_part_of_the_query(retriever, embedder):
    question = "How many are there?"
    plain = retriever.retrieve(question, "school", top_k=1, expand_foreign_keys=False)
    with_evidence = retriever.retrieve(
        question, "school", evidence="count the building floors",
        top_k=1, expand_foreign_keys=False,
    )
    assert embedder.calls[-1] == ["How many are there? count the building floors"]
    assert with_evidence.tables == ["building"]
    assert plain.scores != with_evidence.scores
    assert query_text("q", "  ") == "q"


def test_table_embeddings_are_computed_once_per_database(retriever, embedder):
    for question in ["teacher salary", "student age", "course title"]:
        retriever.retrieve(question, "school", top_k=1)
    retriever.retrieve("animal species", "zoo", top_k=1)
    retriever.retrieve("keeper name", "zoo", top_k=1)

    table_calls = [call for call in embedder.calls if len(call) > 1 or ":" in call[0]]
    assert len(table_calls) == 2  # one batch for school, one for zoo
    assert len(embedder.calls) == 2 + 5  # plus one query embedding per question


# --- adaptive budget -------------------------------------------------------

BRIDGE_QUESTION = "names of students taking the course with title Databases"


def full_input(question):
    """The build_input of a T5-like model: prefix, then the schema text."""
    return lambda schema_text: f"{question} | school | {schema_text}"


def input_tokens(retriever, question, tables):
    """Full input length with the fake tokenizer, EOS included."""
    text = full_input(question)(serialize_schema(retriever.schemas["school"],
                                                 subset={t: None for t in tables}))
    return len(text.split()) + 1


ALL_TABLES = ["student", "course", "enrollment", "teacher", "building"]


def adaptive(retriever, question, limit, **kwargs):
    return retriever.retrieve(question, "school", max_input_tokens=limit,
                              tokenizer=WhitespaceTokenizer(), build_input=full_input(question),
                              **kwargs)


def test_adaptive_keeps_everything_when_the_full_schema_fits(retriever):
    question = "teacher salary"
    limit = input_tokens(retriever, question, ALL_TABLES)
    selection = adaptive(retriever, question, limit)
    assert selection.tables == ALL_TABLES
    assert selection.bridges == []
    assert set(selection.scores) == set(ALL_TABLES)


def test_adaptive_drops_tables_only_when_too_long(retriever):
    question = "teacher salary office building address"
    full = input_tokens(retriever, question, ALL_TABLES)
    selection = adaptive(retriever, question, full - 1, expand_foreign_keys=False)
    assert len(selection.tables) < len(ALL_TABLES)
    assert {"teacher", "building"} <= set(selection.tables)  # the two best are kept
    assert selection.tables == [t for t in ALL_TABLES if t in selection.subset]  # schema order
    assert input_tokens(retriever, question, selection.tables) <= full - 1


def test_adaptive_never_exceeds_the_limit(retriever):
    question = "student name age course title teacher salary building address"
    for limit in range(5, 60):
        selection = adaptive(retriever, question, limit)
        used = input_tokens(retriever, question, selection.tables)
        assert used <= limit or len(selection.tables) == 1


def test_adaptive_keeps_the_top_table_even_if_too_long(retriever):
    selection = adaptive(retriever, "teacher salary office", 1)
    assert selection.tables == ["teacher"]


def test_adaptive_counts_the_question_prefix(retriever):
    # Same tables, longer question: less room for schema.
    short_q = "teacher salary office building address"
    long_q = short_q + " please" * 12
    limit = input_tokens(retriever, short_q, ["teacher", "building"])
    assert adaptive(retriever, short_q, limit, expand_foreign_keys=False).tables == [
        "teacher", "building"]
    assert adaptive(retriever, long_q, limit, expand_foreign_keys=False).tables == ["teacher"]


def test_adaptive_bridge_only_if_it_fits(retriever):
    pair = input_tokens(retriever, BRIDGE_QUESTION, ["student", "course"])
    with_bridge = input_tokens(retriever, BRIDGE_QUESTION, ["student", "course", "enrollment"])
    # Room for the two best tables but not the bridge: no bridge.
    tight = adaptive(retriever, BRIDGE_QUESTION, pair)
    assert tight.tables == ["student", "course"] and tight.bridges == []
    # Room for exactly the bridge (but not the full schema).
    roomy = adaptive(retriever, BRIDGE_QUESTION, with_bridge)
    assert {"student", "course", "enrollment"} <= set(roomy.tables)
    assert input_tokens(retriever, BRIDGE_QUESTION, roomy.tables) <= with_bridge


def test_adaptive_argument_checks(retriever):
    tok, build = WhitespaceTokenizer(), full_input("q")
    with pytest.raises(ValueError):
        retriever.retrieve("q", "school", max_input_tokens=50, tokenizer=tok)  # no build_input
    with pytest.raises(ValueError):
        retriever.retrieve("q", "school", max_input_tokens=50, build_input=build)  # no tokenizer
    with pytest.raises(ValueError):
        retriever.retrieve("q", "school", max_input_tokens=50, tokenizer=tok, build_input=build,
                           top_k=2)
    with pytest.raises(ValueError):
        retriever.retrieve("q", "school", max_input_tokens=50, tokenizer=tok, build_input=build,
                           token_budget=20)


def test_fixed_and_top_k_modes_unchanged_by_adaptive_arguments(retriever):
    # Explicit None for the new arguments gives the old behavior.
    a = retriever.retrieve(BRIDGE_QUESTION, "school", top_k=2)
    b = retriever.retrieve(BRIDGE_QUESTION, "school", top_k=2, max_input_tokens=None,
                           build_input=None)
    assert a == b


def test_score_tables_batch_matches_single_scoring(retriever, embedder):
    queries = [("teacher salary", "school", None), ("animal species", "zoo", None),
               ("How many?", "school", "count building floors")]
    single = [retriever.score_tables(q, db, ev) for q, db, ev in queries]
    calls_before = len(embedder.calls)
    batch = retriever.score_tables_batch(queries)
    assert batch == single
    assert len(embedder.calls) == calls_before + 1  # all queries in one encode call
    assert retriever.score_tables_batch([]) == []


def test_retriever_accepts_loaded_schemas(tables_json, embedder):
    from common.schema import load_schemas

    retriever = TableRetriever(load_schemas(tables_json), embedder)
    assert retriever.retrieve("teacher salary", "school", top_k=1).tables == ["teacher"]


def test_unknown_db_raises(retriever):
    with pytest.raises(KeyError):
        retriever.retrieve("q", "no_such_db")


# ---------------------------------------------------------------------------
# ExampleRetriever
# ---------------------------------------------------------------------------

ROWS = [
    {"id": "t0", "db_id": "school", "question": "How many students are there?",
     "gold_sql": "SELECT count(*) FROM student"},
    {"id": "t1", "db_id": "school", "question": "How many students are there in total?",
     "gold_sql": "SELECT count(*) FROM student"},
    {"id": "t2", "db_id": "zoo", "question": "How many animals are there?",
     "gold_sql": "SELECT count(*) FROM animal"},
    {"id": "t3", "db_id": "zoo", "question": "List the species of every animal.",
     "gold_sql": "SELECT species FROM animal"},
    {"id": "t4", "db_id": "shop", "question": "What is the average price of products?",
     "gold_sql": "SELECT avg(price) FROM product", "evidence": "price is in dollars"},
]


def test_similar_returns_most_similar_first():
    examples = ExampleRetriever(ROWS, WordOverlapEmbedder())
    results = examples.similar("How many students are there?", 2, query_id="t0")
    assert [r["id"] for r in results] == ["t1", "t2"]
    assert set(results[0]) == {"id", "db_id", "question", "gold_sql", "evidence", "score"}
    assert results[0]["score"] >= results[1]["score"]


def test_similar_never_returns_the_query_itself():
    examples = ExampleRetriever(ROWS, WordOverlapEmbedder())
    for row in ROWS:
        results = examples.similar(row["question"], len(ROWS), query_id=row["id"])
        assert row["id"] not in {r["id"] for r in results}
        assert len(results) == len(ROWS) - 1
        # Also when the caller passes it as an exclusion instead.
        results = examples.similar(row["question"], len(ROWS), exclude_ids=[row["id"]])
        assert row["id"] not in {r["id"] for r in results}


def test_similar_respects_exclusions():
    examples = ExampleRetriever(ROWS, WordOverlapEmbedder())
    results = examples.similar("How many students are there?", 10,
                               exclude_ids=["t1"], exclude_db_ids=["zoo"])
    assert [r["id"] for r in results] == ["t0", "t4"]
    assert examples.similar("anything", 0) == []


def test_similar_embeds_training_questions_once():
    embedder = WordOverlapEmbedder()
    examples = ExampleRetriever(ROWS, embedder)
    examples.similar("a", 1)
    examples.similar("b", 1)
    assert embedder.calls[0] == [r["question"] for r in ROWS]
    assert len(embedder.calls) == 3
