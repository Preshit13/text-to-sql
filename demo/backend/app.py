"""FastAPI backend of the demo app.

Endpoints (all JSON, under /api):

    GET  /api/health
    GET  /api/models
    POST /api/models/{model_id}/load          load a model ahead of the first question
    GET  /api/databases
    GET  /api/databases/{dataset}/{db_id}/schema
    GET  /api/databases/{dataset}/{db_id}/examples
    POST /api/query                           question -> SQL -> rows
    POST /api/execute                         run user-edited SQL (SELECT/WITH only)

Errors are returned as ``{"error": {"code": ..., "message": ...}}`` with a
suitable status code; stack traces are logged, never sent to the browser.

If demo/frontend/dist exists (``npm run build``), the built frontend is served
at ``/``, so ``python -m demo.backend`` runs the whole app from one command.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from approach3_linking.labels import extract_links
from common import paths
from common.schema import Schema
from demo.backend.catalog import Catalog, UnknownDatabase, pick_examples, schema_to_json
from demo.backend.execution import UnsafeQuery, check_read_only, run_query
from demo.backend.registry import ModelRegistry, ModelUnavailable
from demo.backend.settings import DemoSettings, load_settings

logger = logging.getLogger("demo")

FRONTEND_DIST = os.path.join(paths.REPO_DIR, "demo", "frontend", "dist")
MAX_QUESTION_LENGTH = 1000
MAX_SQL_LENGTH = 20000


def frontend_built() -> bool:
    return os.path.isfile(os.path.join(FRONTEND_DIST, "index.html"))


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=MAX_QUESTION_LENGTH)
    dataset: str
    db_id: str
    evidence: str | None = Field(None, max_length=MAX_QUESTION_LENGTH)
    model_id: str
    # Run the ambiguity check (if the server has it enabled).
    check_ambiguity: bool = True
    # The user's answer to a clarifying question. It is added to the question,
    # and the ambiguity check is skipped.
    clarification: str | None = Field(None, max_length=300)


class ExecuteRequest(BaseModel):
    sql: str = Field(..., max_length=MAX_SQL_LENGTH)
    dataset: str
    db_id: str


# ---------------------------------------------------------------------------
# Ambiguity check
# ---------------------------------------------------------------------------


class AmbiguityChecker:
    """shared.ambiguity.SchemaAmbiguityDetector behind a lock, built on first use."""

    def __init__(self, embedder: Callable[[], Any], threshold: float):
        self._embedder = embedder
        self._threshold = threshold
        self._detector = None
        self._lock = threading.Lock()

    def check(self, question: str, schema: Schema, evidence: str | None):
        from shared.ambiguity import SchemaAmbiguityDetector

        from shared.ambiguity import AmbiguityResult

        with self._lock:
            if self._detector is None:
                self._detector = SchemaAmbiguityDetector(self._embedder(), threshold=self._threshold)
            result = self._detector.check(question, schema, evidence)
        if result.ambiguous and result.alternatives and _foreign_key_pair(schema, *result.alternatives):
            # A foreign key and the key it references hold the same values: both readings agree.
            return AmbiguityResult(ambiguous=False, score=result.score)
        return result


def _foreign_key_pair(schema: Schema, first: str, second: str | None) -> bool:
    """True if two ``table.column`` items are the two ends of one foreign key."""
    if second is None or "." not in first or "." not in second:
        return False
    a, b = tuple(first.lower().split(".", 1)), tuple(second.lower().split(".", 1))
    for fk in schema.foreign_keys:
        ends = {(fk.from_table.lower(), fk.from_column.lower()), (fk.to_table.lower(), fk.to_column.lower())}
        if {a, b} == ends:
            return True
    return False


def clarification_options(alternatives: tuple[str, str | None]) -> list[dict[str, str]]:
    """Choices for the clarifying card: a label to show and the hint added to the question."""
    from shared.ambiguity import readable, words

    def hint(item: str) -> str:
        if "." in item:
            table, column = item.split(".", 1)
            return f"use {words(column)} from {words(table)}"
        return f"use the {words(item)} table"

    first, second = alternatives
    options = [{"label": readable(first), "value": hint(first), "item": first}]
    if second is not None:
        options.append({"label": readable(second), "value": hint(second), "item": second})
    return options


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def create_app(
    settings: DemoSettings | None = None,
    catalog: Catalog | None = None,
    registry: ModelRegistry | None = None,
    ambiguity: AmbiguityChecker | None = None,
    serve_frontend: bool = True,
) -> FastAPI:
    """Build the app. Tests pass their own catalog, registry (fake models) and checker."""
    settings = settings or load_settings()
    catalog = catalog or Catalog()

    embedder_lock = threading.Lock()
    embedder_box: dict[str, Any] = {}

    def shared_embedder():
        """One sentence embedder for the whole app (retrieval + ambiguity check)."""
        with embedder_lock:
            if "e" not in embedder_box:
                from shared.retrieval import SentenceTransformerEmbedder

                embedder_box["e"] = SentenceTransformerEmbedder(settings.ambiguity.embedding_model)
            return embedder_box["e"]

    registry = registry or ModelRegistry(settings.models, embedder=shared_embedder)
    if ambiguity is None and settings.ambiguity.enabled:
        ambiguity = AmbiguityChecker(shared_embedder, settings.ambiguity.threshold)

    app = FastAPI(title="Text-to-SQL demo", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.registry = registry
    # Loads the sentence embedder now instead of on the first question.
    app.state.warm_up_ambiguity = lambda: shared_embedder().encode(["warm up"])

    # -- errors -------------------------------------------------------------

    def error(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        problems = []
        for e in exc.errors():
            field = ".".join(str(p) for p in e.get("loc", ()) if p != "body")
            problems.append(f"{field}: {e.get('msg')}" if field else str(e.get("msg")))
        return error(422, "invalid_request", "Invalid request. " + "; ".join(problems))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = "not_found" if exc.status_code == 404 else "http_error"
        message = "Not found." if exc.status_code == 404 else str(exc.detail)
        return error(exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        logger.exception("Unhandled error", exc_info=exc)
        return error(500, "internal_error", "Something went wrong on the server. Check the backend log for details.")

    # -- helpers ------------------------------------------------------------

    def get_schema(dataset: str, db_id: str) -> Schema:
        try:
            return catalog.schema(dataset, db_id)
        except UnknownDatabase as exc:
            raise ApiError(404, "unknown_database", str(exc.args[0])) from None

    def get_model(model_id: str, dataset: str):
        try:
            return registry.get(model_id, dataset)
        except KeyError:
            raise ApiError(404, "unknown_model", f"Unknown model {model_id!r}.") from None
        except ModelUnavailable as exc:
            raise ApiError(503, "model_unavailable", str(exc)) from None

    def links(sql: str, schema: Schema) -> tuple[list[str], list[list[str]]]:
        try:
            found = extract_links(sql, schema)
        except Exception:  # noqa: BLE001 - parse failures just mean no highlighting
            return [], []
        return found.tables, [[t, c] for t, c in found.columns]

    execution = settings.execution

    def run(db_path: str, sql: str):
        return run_query(
            db_path, sql, timeout=execution.timeout_seconds,
            row_cap=execution.row_cap, count_limit=execution.count_limit,
        )

    # -- routes -------------------------------------------------------------

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "datasets": sorted(catalog.sources),
            "models_loaded": registry.loaded_ids(),
            "features": {
                "ambiguity_check": ambiguity is not None,
                "num_candidates": settings.num_candidates,
                "row_cap": execution.row_cap,
                "timeout_seconds": execution.timeout_seconds,
            },
        }

    @app.get("/api/models")
    def models():
        described = registry.describe()
        default = next((m["id"] for m in described if m["status"] in ("ready", "available")), None)
        return {"models": described, "default_model": default}

    @app.post("/api/models/{model_id}/load")
    def load_model(model_id: str, dataset: str = "spider"):
        if dataset not in catalog.sources:
            raise ApiError(404, "unknown_dataset", f"Unknown dataset {dataset!r}.")
        start = time.perf_counter()
        get_model(model_id, dataset)
        return {"model_id": model_id, "dataset": dataset, "load_ms": round((time.perf_counter() - start) * 1000)}

    @app.get("/api/databases")
    def databases():
        return {
            "datasets": [
                {
                    "id": source.id,
                    "name": source.name,
                    "split": source.split,
                    "databases": catalog.databases(source.id),
                }
                for source in catalog.sources.values()
            ]
        }

    @app.get("/api/databases/{dataset}/{db_id}/schema")
    def schema(dataset: str, db_id: str):
        return schema_to_json(get_schema(dataset, db_id))

    @app.get("/api/databases/{dataset}/{db_id}/examples")
    def examples(dataset: str, db_id: str):
        get_schema(dataset, db_id)
        return {"examples": pick_examples(catalog.questions(dataset, db_id))}

    @app.post("/api/query")
    def query(body: QueryRequest):
        question = " ".join(body.question.split())
        if not question:
            raise ApiError(422, "empty_question", "Please type a question.")
        evidence = (body.evidence or "").strip() or None
        schema_ = get_schema(body.dataset, body.db_id)
        db_path = catalog.db_path(body.dataset, body.db_id)
        if registry.specs.get(body.model_id) is None:
            raise ApiError(404, "unknown_model", f"Unknown model {body.model_id!r}.")

        clarification = (body.clarification or "").strip() or None
        base = {
            "question": question,
            "evidence": evidence,
            "dataset": body.dataset,
            "db_id": body.db_id,
            "model_id": body.model_id,
            "clarification": clarification,
        }

        # 1. Ambiguity check.
        ambiguity_ms = None
        if ambiguity is not None and body.check_ambiguity and clarification is None:
            start = time.perf_counter()
            try:
                result = ambiguity.check(question, schema_, evidence)
            except Exception:  # noqa: BLE001 - an optional step; answer the question anyway
                logger.exception("Ambiguity check failed; continuing without it")
                result = None
            ambiguity_ms = round((time.perf_counter() - start) * 1000, 1)
            if result is not None and result.ambiguous and result.alternatives:
                return {
                    **base,
                    "status": "clarify",
                    "clarification_request": {
                        "question": result.clarification,
                        "options": clarification_options(result.alternatives),
                        "score": round(float(result.score), 3),
                    },
                    "ambiguity_ms": ambiguity_ms,
                }

        # 2. Generate candidates, execute them in order, keep the first that runs.
        model_question = f"{question} ({clarification})" if clarification else question
        was_loaded = registry.is_loaded(body.model_id, body.dataset)
        loaded = get_model(body.model_id, body.dataset)
        start = time.perf_counter()
        with loaded.lock:
            try:
                candidates = loaded.model.predict(
                    model_question, body.db_id, evidence=evidence, num_candidates=settings.num_candidates
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("predict failed")
                raise ApiError(500, "model_error", f"The model failed to generate SQL: {exc}") from None
        model_ms = (time.perf_counter() - start) * 1000

        candidates = [" ".join(str(c).split()) for c in candidates if c and str(c).strip()]
        attempts: list[dict[str, Any]] = []
        chosen = None
        result = None
        tried: dict[str, int] = {}  # query without a trailing ";" -> first candidate index
        for index, sql in enumerate(candidates):
            if chosen is not None:
                attempts.append({"index": index, "sql": sql, "status": "skipped", "error": None, "execution_ms": None})
                continue
            key = sql.rstrip(";").strip()
            if key in tried:
                # Beam search sometimes repeats a failed query (e.g. with a ";"); don't run it again.
                attempts.append({"index": index, "sql": sql, "status": "error",
                                 "error": f"Same query as candidate {tried[key] + 1}.", "execution_ms": None})
                continue
            tried[key] = index
            try:
                safe_sql = check_read_only(sql)
            except UnsafeQuery as exc:
                attempts.append({"index": index, "sql": sql, "status": "error", "error": str(exc), "execution_ms": None})
                continue
            outcome = run(db_path, safe_sql)
            attempts.append(
                {
                    "index": index,
                    "sql": sql,
                    "status": "ok" if outcome.ok else "error",
                    "error": outcome.error,
                    "execution_ms": round(outcome.execution_ms, 1),
                }
            )
            if outcome.ok:
                chosen, result = index, outcome

        retrieved = None
        if loaded.retrieved_tables is not None:
            try:
                retrieved = loaded.retrieved_tables(model_question, body.db_id, evidence)
            except Exception:  # noqa: BLE001 - optional information
                logger.exception("retrieved_tables failed")

        final_sql = candidates[chosen] if chosen is not None else (candidates[0] if candidates else "")
        tables_used, columns_used = links(final_sql, schema_) if final_sql else ([], [])
        response = {
            **base,
            "status": "ok" if chosen is not None else "failed",
            "sql": final_sql,
            "chosen_index": chosen,
            "attempts": attempts,
            "model_latency_ms": round(model_ms, 1),
            "model_was_loaded": was_loaded,
            "ambiguity_ms": ambiguity_ms,
            "tables_used": tables_used,
            "columns_used": columns_used,
            "retrieved_tables": retrieved,
        }
        if result is not None:
            response.update(result.to_json())
        else:
            response.update(
                {
                    "columns": [], "rows": [], "row_count": 0, "total_rows": 0, "total_exact": True,
                    "truncated": False, "execution_ms": None,
                    "error": "None of the generated queries ran on this database."
                    if candidates else "The model returned no SQL.",
                }
            )
        return response

    @app.post("/api/execute")
    def execute(body: ExecuteRequest):
        schema_ = get_schema(body.dataset, body.db_id)
        try:
            sql = check_read_only(body.sql)
        except UnsafeQuery as exc:
            raise ApiError(400, "unsafe_query", str(exc)) from None
        outcome = run(catalog.db_path(body.dataset, body.db_id), sql)
        if not outcome.ok:
            raise ApiError(400, "sql_error", outcome.error or "The query failed.")
        tables_used, columns_used = links(sql, schema_)
        return {
            "status": "ok",
            "sql": sql,
            "tables_used": tables_used,
            "columns_used": columns_used,
            **outcome.to_json(),
        }

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    def api_not_found(rest: str):
        raise ApiError(404, "not_found", f"No API endpoint /api/{rest}.")

    # -- built frontend -----------------------------------------------------

    if serve_frontend and frontend_built():
        assets = os.path.join(FRONTEND_DIST, "assets")
        if os.path.isdir(assets):
            app.mount("/assets", StaticFiles(directory=assets), name="assets")
        index = os.path.join(FRONTEND_DIST, "index.html")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            # Files at the top of dist/ (favicon, ...); anything else is the single-page app.
            candidate = os.path.normpath(os.path.join(FRONTEND_DIST, path))
            if path and candidate.startswith(FRONTEND_DIST) and os.path.isfile(candidate):
                return FileResponse(candidate)
            return FileResponse(index)

    return app


def _make_default_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


# ``uvicorn demo.backend.app:app``. Cheap to import: data and models load on first use.
app = _make_default_app()
