"""Tests for the demo backend. A fake model and a tiny SQLite database: no model loading, no network."""

from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from common.interface import TextToSQLModel
from shared.ambiguity import AmbiguityResult
from demo.backend.app import create_app
from demo.backend.catalog import Catalog, DatasetSource, pick_examples
from demo.backend.execution import UnsafeQuery, check_read_only
from demo.backend.registry import LoadedModel, ModelRegistry
from demo.backend.settings import ExecutionSettings, ModelSpec, parse_settings

DB_ID = "music"

TABLES_JSON = [
    {
        "db_id": DB_ID,
        "table_names_original": ["singer", "concert", "event"],
        "table_names": ["singer", "concert", "event"],
        "column_names_original": [
            [-1, "*"],
            [0, "singer_id"], [0, "name"], [0, "country"], [0, "age"],
            [1, "concert_id"], [1, "singer_id"], [1, "year"],
            [2, "event_id"], [2, "value"],
        ],
        "column_names": [
            [-1, "*"],
            [0, "singer id"], [0, "name"], [0, "country"], [0, "age"],
            [1, "concert id"], [1, "singer id"], [1, "year"],
            [2, "event id"], [2, "value"],
        ],
        "column_types": ["text", "number", "text", "text", "number", "number", "number", "number", "number", "number"],
        "primary_keys": [1, 5, 8],
        "foreign_keys": [[6, 1]],
    }
]

QUESTIONS = [
    ("How many singers do we have?", "SELECT count(*) FROM singer"),
    ("What is the total number of singers?", "SELECT count(*) FROM singer"),
    ("List the names of singers from France.", "SELECT name FROM singer WHERE country = 'France'"),
    ("Show singer names ordered by age.", "SELECT name FROM singer ORDER BY age"),
    ("What is the average age of singers?", "SELECT avg(age) FROM singer"),
    ("How many singers are from each country?", "SELECT country, count(*) FROM singer GROUP BY country"),
    ("Show each concert year with its singer name.",
     "SELECT T2.name, T1.year FROM concert AS T1 JOIN singer AS T2 ON T1.singer_id = T2.singer_id"),
    ("What is the maximum age?", "SELECT max(age) FROM singer"),
]


class FakeModel(TextToSQLModel):
    """Returns fixed candidates and records each call."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def predict(self, question, db_id, evidence=None, num_candidates=1):
        self.calls.append({"question": question, "db_id": db_id, "evidence": evidence, "n": num_candidates})
        return list(self.candidates[:num_candidates])


class FakeAmbiguity:
    def __init__(self, ambiguous=False):
        self.ambiguous = ambiguous
        self.calls = 0

    def check(self, question, schema, evidence):
        self.calls += 1
        if self.ambiguous:
            return AmbiguityResult(
                ambiguous=True, score=0.91, alternatives=("singer", "concert"),
                clarification='Did you mean "singer" or "concert"?',
            )
        return AmbiguityResult(ambiguous=False, score=0.2)


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "tables.json").write_text(json.dumps(TABLES_JSON), encoding="utf-8")
    db_dir = tmp_path / "database" / DB_ID
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / f"{DB_ID}.sqlite")
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER REFERENCES singer(singer_id), year INTEGER);
        CREATE TABLE event (event_id INTEGER PRIMARY KEY, value INTEGER);
        INSERT INTO singer VALUES (1, 'Joe', 'France', 30), (2, 'Ann', 'Spain', 41), (3, 'Li', 'France', 25);
        INSERT INTO concert VALUES (1, 1, 2014), (2, 2, 2015);
        """
    )
    conn.executemany("INSERT INTO event VALUES (?, ?)", [(i, i * 2) for i in range(1, 1201)])
    conn.commit()
    conn.close()
    with open(tmp_path / "dev.jsonl", "w", encoding="utf-8") as f:
        for i, (question, sql) in enumerate(QUESTIONS):
            row = {"id": f"t_{i}", "dataset": "spider", "db_id": DB_ID, "question": question,
                   "evidence": None, "gold_sql": sql, "split": "dev"}
            f.write(json.dumps(row) + "\n")
    return tmp_path


def make_client(data_dir, candidates, ambiguity=None, retrieved=None, row_cap=500, extra_specs=()):
    settings = parse_settings({"num_candidates": 4})
    settings = type(settings)(
        models=(
            ModelSpec(id="fake", name="Fake model", type="fake", enabled=True),
            ModelSpec(id="soon", name="Coming soon", type="fake", enabled=False),
            *extra_specs,
        ),
        num_candidates=4,
        execution=ExecutionSettings(timeout_seconds=5, row_cap=row_cap, count_limit=1000),
        ambiguity=settings.ambiguity,
    )
    model = FakeModel(candidates)
    loads = []

    def load_fake(spec, dataset, context):
        loads.append((spec.id, dataset))
        return LoadedModel(model=model, retrieved_tables=retrieved)

    registry = ModelRegistry(settings.models, loaders={"fake": load_fake}, check_files=False)
    sources = [
        DatasetSource(
            id="spider", name="Spider", split="dev",
            tables_json=str(data_dir / "tables.json"),
            db_root=str(data_dir / "database"),
            questions_jsonl=str(data_dir / "dev.jsonl"),
        ),
        DatasetSource(
            id="bird", name="BIRD", split="dev",
            tables_json=str(data_dir / "missing.json"),
            db_root=str(data_dir / "missing"),
            questions_jsonl=str(data_dir / "missing.jsonl"),
        ),
    ]
    app = create_app(
        settings=settings, catalog=Catalog(sources), registry=registry,
        ambiguity=ambiguity or FakeAmbiguity(), serve_frontend=False,
    )
    client = TestClient(app, raise_server_exceptions=False)
    client.fake_model = model
    client.loads = loads
    return client


def ask(client, question="How many singers do we have?", **extra):
    body = {"question": question, "dataset": "spider", "db_id": DB_ID, "model_id": "fake", **extra}
    return client.post("/api/query", json=body)


# --- simple endpoints -------------------------------------------------------


def test_health(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["datasets"] == ["spider"]  # BIRD files are missing, so it is skipped
    assert body["features"]["ambiguity_check"] is True


def test_models_lists_enabled_and_coming_soon(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    body = client.get("/api/models").json()
    status = {m["id"]: m["status"] for m in body["models"]}
    assert status == {"fake": "available", "soon": "coming_soon"}
    assert body["default_model"] == "fake"

    ask(client)  # loads the model
    status = {m["id"]: m["status"] for m in client.get("/api/models").json()["models"]}
    assert status["fake"] == "ready"


def test_models_marks_missing_checkpoint_unavailable(tmp_path):
    spec = ModelSpec(id="t5", name="T5", type="t5", config="configs/t5_spider_base.yaml",
                     checkpoint=str(tmp_path / "nowhere"), enabled=True)
    registry = ModelRegistry([spec], loaders={"t5": lambda *a: None})
    status, reason = registry.status(spec)
    assert status == "unavailable" and "checkpoint" in reason


def test_databases_skips_missing_dataset(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    body = client.get("/api/databases").json()
    assert [d["id"] for d in body["datasets"]] == ["spider"]
    assert body["datasets"][0]["databases"] == [{"db_id": DB_ID, "table_count": 3, "question_count": len(QUESTIONS)}]


def test_schema(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    body = client.get(f"/api/databases/spider/{DB_ID}/schema").json()
    tables = {t["name"]: t for t in body["tables"]}
    assert list(tables) == ["singer", "concert", "event"]
    assert tables["singer"]["primary_key"] == ["singer_id"]
    singer_id = tables["concert"]["columns"][1]
    assert singer_id["name"] == "singer_id" and singer_id["references"] == [{"table": "singer", "column": "singer_id"}]
    assert tables["singer"]["columns"][1] == {"name": "name", "type": "text", "is_primary_key": False, "references": []}
    assert body["foreign_keys"] == [
        {"from_table": "concert", "from_column": "singer_id", "to_table": "singer", "to_column": "singer_id"}
    ]


def test_schema_unknown_database_is_a_json_404(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    for url in ("/api/databases/spider/nope/schema", "/api/databases/bird/x/schema"):
        response = client.get(url)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "unknown_database"


def test_examples_are_varied_and_deduplicated(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    examples = client.get(f"/api/databases/spider/{DB_ID}/examples").json()["examples"]
    questions = [e["question"] for e in examples]
    assert 4 <= len(questions) <= 6
    assert len(set(questions)) == len(questions)
    # The two paraphrases of "SELECT count(*) FROM singer": only the shorter is kept.
    assert "How many singers do we have?" in questions
    assert "What is the total number of singers?" not in questions


def test_pick_examples_keeps_evidence():
    rows = [{"question": f"Q{i}?", "gold_sql": f"SELECT {i}", "evidence": f"hint {i}"} for i in range(10)]
    picked = pick_examples(rows, n=5)
    assert len(picked) == 5 and all(p["evidence"].startswith("hint") for p in picked)


# --- /api/query -------------------------------------------------------------


def test_query_returns_rows_and_links(data_dir):
    client = make_client(data_dir, ["SELECT name, age FROM singer WHERE country = 'France' ORDER BY age"])
    response = ask(client, "Which singers are from France?")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chosen_index"] == 0
    assert body["columns"] == ["name", "age"]
    assert body["rows"] == [["Li", 25], ["Joe", 30]]
    assert body["total_rows"] == 2 and body["truncated"] is False
    assert body["tables_used"] == ["singer"]
    assert ["singer", "country"] in body["columns_used"]
    assert body["retrieved_tables"] is None
    assert isinstance(body["model_latency_ms"], float) and isinstance(body["execution_ms"], float)
    assert client.fake_model.calls[0]["n"] == 4


def test_query_falls_back_to_first_candidate_that_runs(data_dir):
    candidates = [
        "SELECT nme FROM singer",           # no such column
        "DELETE FROM singer",               # not a SELECT: rejected without running
        "SELECT count(*) FROM singer",      # runs: chosen
        "SELECT count(*) FROM concert",     # never tried
    ]
    client = make_client(data_dir, candidates)
    body = ask(client).json()
    assert body["status"] == "ok"
    assert body["chosen_index"] == 2
    assert body["sql"] == "SELECT count(*) FROM singer"
    assert body["rows"] == [[3]]
    statuses = [a["status"] for a in body["attempts"]]
    assert statuses == ["error", "error", "ok", "skipped"]
    assert "no such column" in body["attempts"][0]["error"]
    assert "SELECT" in body["attempts"][1]["error"]
    # The database was not changed by the DELETE candidate.
    assert ask(client).json()["rows"] == [[3]]


def test_query_does_not_rerun_a_repeated_failed_candidate(data_dir):
    client = make_client(data_dir, ["SELECT nme FROM singer", "SELECT nme FROM singer;", "SELECT name FROM singer"])
    body = ask(client).json()
    assert [a["status"] for a in body["attempts"]] == ["error", "error", "ok"]
    assert body["attempts"][1]["error"] == "Same query as candidate 1."
    assert body["attempts"][1]["execution_ms"] is None
    assert body["chosen_index"] == 2


def test_query_when_no_candidate_runs(data_dir):
    client = make_client(data_dir, ["SELECT x FROM nowhere", "SELECT y FROM nowhere"])
    response = ask(client)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["chosen_index"] is None
    assert body["sql"] == "SELECT x FROM nowhere"
    assert [a["status"] for a in body["attempts"]] == ["error", "error"]
    assert body["rows"] == [] and body["error"]


def test_query_caps_rows_and_reports_total(data_dir):
    client = make_client(data_dir, ["SELECT * FROM event"], row_cap=500)
    body = ask(client, "Show all events").json()
    assert body["row_count"] == 500 and len(body["rows"]) == 500
    assert body["total_rows"] == 1000 and body["total_exact"] is False  # count_limit is 1000
    assert body["truncated"] is True

    client = make_client(data_dir, ["SELECT * FROM event WHERE event_id <= 700"], row_cap=500)
    body = ask(client, "Show the first events").json()
    assert body["row_count"] == 500 and body["total_rows"] == 700 and body["total_exact"] is True


def test_query_reports_retrieved_tables(data_dir):
    client = make_client(data_dir, ["SELECT count(*) FROM singer"],
                         retrieved=lambda q, db, ev: ["singer", "concert"])
    body = ask(client).json()
    assert body["retrieved_tables"] == ["singer", "concert"]


def test_query_model_is_loaded_once(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    first = ask(client).json()
    second = ask(client).json()
    assert client.loads == [("fake", "spider")]
    assert first["model_was_loaded"] is False and second["model_was_loaded"] is True


def test_query_errors_are_json(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    cases = [
        (ask(client, model_id="nope"), 404, "unknown_model"),
        (ask(client, model_id="soon"), 503, "model_unavailable"),
        (ask(client, db_id="nope"), 404, "unknown_database"),
        (ask(client, "   "), 422, "empty_question"),
        (client.post("/api/query", json={"question": "x"}), 422, "invalid_request"),
        (client.get("/api/does-not-exist"), 404, "not_found"),
    ]
    for response, status, code in cases:
        assert response.status_code == status, response.text
        assert response.json()["error"]["code"] == code
        assert "Traceback" not in response.text


def test_model_crash_is_a_clean_500(data_dir):
    client = make_client(data_dir, ["SELECT 1"])

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    client.fake_model.predict = boom
    response = ask(client)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "model_error"
    assert "Traceback" not in response.text


# --- ambiguity --------------------------------------------------------------


def test_ambiguous_question_returns_clarification_instead_of_sql(data_dir):
    ambiguity = FakeAmbiguity(ambiguous=True)
    client = make_client(data_dir, ["SELECT count(*) FROM singer"], ambiguity=ambiguity)
    body = ask(client, "How many performers are there?").json()
    assert body["status"] == "clarify"
    request = body["clarification_request"]
    assert request["question"] == 'Did you mean "singer" or "concert"?'
    assert [o["label"] for o in request["options"]] == ["singer", "concert"]
    assert request["options"][0]["value"] == "use the singer table"
    assert "sql" not in body
    assert client.fake_model.calls == []  # no SQL was generated


def test_clarified_question_is_resubmitted_with_the_answer(data_dir):
    ambiguity = FakeAmbiguity(ambiguous=True)
    client = make_client(data_dir, ["SELECT count(*) FROM singer"], ambiguity=ambiguity)
    body = ask(client, "How many performers are there?", clarification="use the singer table").json()
    assert body["status"] == "ok"
    assert body["clarification"] == "use the singer table"
    assert ambiguity.calls == 0
    assert client.fake_model.calls[0]["question"] == "How many performers are there? (use the singer table)"


def test_ambiguity_check_can_be_turned_off_per_request(data_dir):
    ambiguity = FakeAmbiguity(ambiguous=True)
    client = make_client(data_dir, ["SELECT count(*) FROM singer"], ambiguity=ambiguity)
    body = ask(client, check_ambiguity=False).json()
    assert body["status"] == "ok" and ambiguity.calls == 0


def test_a_crashing_ambiguity_check_does_not_block_the_answer(data_dir):
    ambiguity = FakeAmbiguity()
    ambiguity.check = lambda *a: (_ for _ in ()).throw(OSError("embedder not downloaded"))
    client = make_client(data_dir, ["SELECT count(*) FROM singer"], ambiguity=ambiguity)
    body = ask(client).json()
    assert body["status"] == "ok" and body["rows"] == [[3]]


def test_foreign_key_pairs_are_not_treated_as_ambiguous(data_dir):
    from demo.backend.app import AmbiguityChecker

    class Stub:
        def __init__(self, pair):
            self.pair = pair

        def check(self, question, schema, evidence):
            return AmbiguityResult(ambiguous=True, score=0.9, alternatives=self.pair, clarification="?")

    schema = Catalog([DatasetSource("spider", "Spider", "dev", str(data_dir / "tables.json"),
                                    str(data_dir / "database"), str(data_dir / "dev.jsonl"))]).schema("spider", DB_ID)
    checker = AmbiguityChecker(embedder=lambda: None, threshold=0.84)
    checker._detector = Stub(("concert.singer_id", "singer.singer_id"))  # the two ends of a foreign key
    assert checker.check("q", schema, None).ambiguous is False
    checker._detector = Stub(("singer.name", "singer.country"))
    assert checker.check("q", schema, None).ambiguous is True


def test_unambiguous_question_goes_straight_to_sql(data_dir):
    ambiguity = FakeAmbiguity(ambiguous=False)
    client = make_client(data_dir, ["SELECT count(*) FROM singer"], ambiguity=ambiguity)
    body = ask(client).json()
    assert body["status"] == "ok" and ambiguity.calls == 1
    assert isinstance(body["ambiguity_ms"], float)


# --- /api/execute -----------------------------------------------------------


def execute(client, sql, db_id=DB_ID):
    return client.post("/api/execute", json={"sql": sql, "dataset": "spider", "db_id": db_id})


def test_execute_runs_select_and_with(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    body = execute(client, "SELECT name FROM singer ORDER BY name;").json()
    assert body["rows"] == [["Ann"], ["Joe"], ["Li"]] and body["columns"] == ["name"]
    assert body["tables_used"] == ["singer"]

    body = execute(client, "WITH old AS (SELECT * FROM singer WHERE age > 28) SELECT count(*) AS n FROM old").json()
    assert body["rows"] == [[2]] and body["columns"] == ["n"]


def test_execute_caps_rows(data_dir):
    client = make_client(data_dir, ["SELECT 1"], row_cap=500)
    body = execute(client, "SELECT * FROM event").json()
    assert body["row_count"] == 500 and body["truncated"] is True


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM singer",
        "UPDATE singer SET age = 1",
        "INSERT INTO singer VALUES (9, 'x', 'y', 1)",
        "DROP TABLE singer",
        "PRAGMA table_info(singer)",
        "ATTACH DATABASE 'x.db' AS x",
        "SELECT 1; DELETE FROM singer",
        "SELECT 1; SELECT 2",
        "WITH x AS (SELECT 1) DELETE FROM singer",
        "CREATE TABLE t (a)",
        "",
        "   ",
    ],
)
def test_execute_rejects_anything_but_one_select(data_dir, sql):
    client = make_client(data_dir, ["SELECT 1"])
    response = execute(client, sql)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsafe_query"
    # Nothing was changed.
    assert execute(client, "SELECT count(*) FROM singer").json()["rows"] == [[3]]


def test_execute_sql_error_is_reported(data_dir):
    client = make_client(data_dir, ["SELECT 1"])
    response = execute(client, "SELECT nme FROM singer")
    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "sql_error" and "no such column" in body["message"]


def test_check_read_only_allows_semicolons_in_strings():
    assert check_read_only("SELECT * FROM t WHERE a = 'x; DROP TABLE t';") == "SELECT * FROM t WHERE a = 'x; DROP TABLE t'"
    assert check_read_only("-- comment\nSELECT 1") == "-- comment\nSELECT 1"
    with pytest.raises(UnsafeQuery):
        check_read_only("-- SELECT\nDELETE FROM t")


# --- config -----------------------------------------------------------------


def test_repo_demo_config_parses():
    from demo.backend.settings import load_settings

    settings = load_settings()
    enabled = [m for m in settings.models if m.enabled]
    assert enabled and enabled[0].id == "t5-spider"
    assert enabled[0].config_path.endswith("t5_spider_base.yaml")
    assert {m.id for m in settings.models if not m.enabled} >= {"qwen-sft-dpo", "linking-generator"}


def test_parse_settings_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        parse_settings({"models": [{"id": "a"}, {"id": "a"}]})
