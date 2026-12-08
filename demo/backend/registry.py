"""The models the demo offers, loaded lazily and kept in memory.

The app calls models only through ``common.interface.TextToSQLModel.predict``.
A model entry in demo/config.yaml names a ``type``; :data:`LOADERS` maps each
type to a function that builds the model. To plug in another approach, write
a loader with the signature of :func:`load_t5` and add it to :data:`LOADERS`::

    def load_qwen(spec: ModelSpec, dataset: str, context: LoaderContext) -> LoadedModel:
        from approach1_qwen.model import QwenTextToSQL
        return LoadedModel(QwenTextToSQL(spec.checkpoint_path, ...))

    LOADERS["qwen"] = load_qwen

then set ``enabled: true`` on its entry. The UI needs no changes.

A model is loaded the first time it is used for a dataset (``spider`` or
``bird``) and kept. Loading is serialized by a lock, so a model is never
loaded twice, and only one model is ever being loaded at a time.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from common.interface import TextToSQLModel
from demo.backend.settings import ModelSpec

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    """A model ready for one dataset.

    Attributes:
        model: The model; the app calls only ``model.predict``.
        retrieved_tables: Optional ``(question, db_id, evidence) -> table names``,
            for models whose input keeps only some tables (retrieval). None
            when the model sees the full schema.
        lock: predict() calls on one model run one at a time.
    """

    model: TextToSQLModel
    retrieved_tables: Callable[[str, str, str | None], list[str]] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class LoaderContext:
    """Shared resources a loader may use.

    Attributes:
        embedder: A function returning the app's shared sentence embedder
            (loaded on first use), so retrieval and the ambiguity check
            don't each load their own copy.
        cache: Per-loader storage, e.g. to load one checkpoint once and reuse
            it for both datasets.
    """

    embedder: Callable[[], Any]
    cache: dict[str, Any] = field(default_factory=dict)


Loader = Callable[[ModelSpec, str, LoaderContext], LoadedModel]


class ModelUnavailable(RuntimeError):
    """The model can't be used: disabled, not configured, or its files are missing."""


# ---------------------------------------------------------------------------
# T5 (approach 2)
# ---------------------------------------------------------------------------


def _uses_retrieval(config: dict[str, Any]) -> bool:
    return bool((config.get("retrieval") or {}).get("enabled", False))


def load_t5(spec: ModelSpec, dataset: str, context: LoaderContext) -> LoadedModel:
    """approach2_t5.model.T5TextToSQL for ``dataset``.

    The checkpoint is loaded once. For a second dataset, the same weights are
    reused with that dataset's schemas (and retrieval index).
    """
    from approach2_t5.model import T5TextToSQL
    from approach2_t5.preprocess import (
        RetrievalInputs,
        SchemaOptions,
        SchemaTextBuilder,
        load_config,
    )

    config = load_config(spec.config_path)
    retrieval = _uses_retrieval(config)
    embedder = None
    if retrieval:
        shared = context.embedder()
        wanted = (config.get("retrieval") or {}).get("embedding_model")
        # Share the app's embedder only if it is the model this checkpoint was trained with.
        if shared is not None and (wanted is None or getattr(shared, "model_name", None) == wanted):
            embedder = shared

    key = f"t5:{spec.checkpoint_path}"
    base: T5TextToSQL | None = context.cache.get(key)
    if base is None:
        base = T5TextToSQL(spec.checkpoint_path, config, dataset=dataset, embedder=embedder)
        context.cache[key] = base
        model = base
    else:
        # Same weights and tokenizer, this dataset's schemas.
        model = copy.copy(base)
        model.schema_text = SchemaTextBuilder(dataset, "dev", SchemaOptions.from_config(config))
        model.retrieval = (
            RetrievalInputs(dataset, "dev", config, base.tokenizer, embedder) if retrieval else None
        )

    def retrieved_tables(question: str, db_id: str, evidence: str | None) -> list[str]:
        """The tables T5's input keeps, selected exactly as RetrievalInputs.build does."""
        from approach2_t5.preprocess import format_input

        inputs = model.retrieval
        scores = inputs.retriever.score_tables(question, db_id, evidence)

        def build_input(schema_text: str) -> str:
            return format_input(question, db_id, schema_text, evidence)

        if inputs.options.mode == "adaptive":
            mode = {"max_input_tokens": inputs.max_input_length, "build_input": build_input}
        else:
            mode = {"token_budget": inputs.options.schema_budget}
        selection = inputs.retriever.select(
            db_id, scores, tokenizer=inputs.tokenizer,
            expand_foreign_keys=inputs.options.expand_foreign_keys,
            serialize_options=inputs.serialize_options(db_id), **mode,
        )
        return selection.tables

    return LoadedModel(model=model, retrieved_tables=retrieved_tables if retrieval else None)


LOADERS: dict[str, Loader] = {"t5": load_t5}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ModelRegistry:
    """Configured models; each is loaded on first use and then kept.

    Args:
        specs: The ``models:`` entries of demo/config.yaml.
        loaders: Model type -> loader; default :data:`LOADERS`.
        embedder: Returns the shared sentence embedder (see :class:`LoaderContext`).
        check_files: Treat a model whose config or checkpoint is missing on
            disk as unavailable. Tests with fake models turn this off.
    """

    def __init__(
        self,
        specs: tuple[ModelSpec, ...] | list[ModelSpec],
        loaders: dict[str, Loader] | None = None,
        embedder: Callable[[], Any] | None = None,
        check_files: bool = True,
    ):
        self.specs = {s.id: s for s in specs}
        self.loaders = LOADERS if loaders is None else loaders
        self.context = LoaderContext(embedder=embedder or (lambda: None))
        self.check_files = check_files
        self._loaded: dict[tuple[str, str], LoadedModel] = {}
        self._load_lock = threading.Lock()

    def status(self, spec: ModelSpec) -> tuple[str, str | None]:
        """``(status, reason)``: ``ready`` (loaded), ``available``, ``coming_soon``, or ``unavailable``."""
        if not spec.enabled:
            return "coming_soon", None
        if spec.type not in self.loaders:
            return "unavailable", f"No loader for model type {spec.type!r}"
        if self.check_files:
            for label, path in (("config", spec.config_path), ("checkpoint", spec.checkpoint_path)):
                if path and not os.path.exists(path):
                    return "unavailable", f"The {label} {path} was not found"
        if any(model_id == spec.id for model_id, _ in self._loaded):
            return "ready", None
        return "available", None

    def describe(self) -> list[dict[str, Any]]:
        result = []
        for spec in self.specs.values():
            status, reason = self.status(spec)
            result.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "description": spec.description,
                    "type": spec.type,
                    "enabled": spec.enabled,
                    "status": status,
                    "reason": reason,
                    "trained_on": list(spec.trained_on),
                    "loaded_datasets": sorted(d for m, d in self._loaded if m == spec.id),
                }
            )
        return result

    def loaded_ids(self) -> list[str]:
        return sorted({model_id for model_id, _ in self._loaded})

    def is_loaded(self, model_id: str, dataset: str) -> bool:
        return (model_id, dataset) in self._loaded

    def get(self, model_id: str, dataset: str) -> LoadedModel:
        """The model ``model_id`` for ``dataset``, loading it if needed.

        Raises:
            KeyError: unknown model id.
            ModelUnavailable: the model is disabled or can't be loaded.
        """
        spec = self.specs.get(model_id)
        if spec is None:
            raise KeyError(model_id)
        key = (model_id, dataset)
        loaded = self._loaded.get(key)
        if loaded is not None:
            return loaded

        status, reason = self.status(spec)
        if status == "coming_soon":
            raise ModelUnavailable(f"{spec.name} is not available yet.")
        if status == "unavailable":
            raise ModelUnavailable(f"{spec.name} can't be loaded: {reason}.")

        with self._load_lock:
            loaded = self._loaded.get(key)
            if loaded is None:
                start = time.perf_counter()
                logger.info("Loading model %s for %s ...", model_id, dataset)
                try:
                    loaded = self.loaders[spec.type](spec, dataset, self.context)
                except Exception as exc:  # noqa: BLE001 - reported to the user as unavailable
                    logger.exception("Loading model %s failed", model_id)
                    raise ModelUnavailable(f"{spec.name} failed to load: {exc}") from exc
                logger.info("Loaded %s for %s in %.1f s", model_id, dataset, time.perf_counter() - start)
                self._loaded[key] = loaded
        return loaded
