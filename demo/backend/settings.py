"""Read demo/config.yaml: the models the app offers and its execution settings."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from common import paths

DEFAULT_CONFIG_PATH = os.path.join(paths.REPO_DIR, "demo", "config.yaml")

_ID = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class ModelSpec:
    """One entry of ``models:`` in demo/config.yaml."""

    id: str
    name: str
    description: str = ""
    type: str = ""
    config: str | None = None
    checkpoint: str | None = None
    trained_on: tuple[str, ...] = ()
    enabled: bool = False

    def resolve(self, path: str | None) -> str | None:
        """A config/checkpoint path from the file, made absolute against the repo root."""
        if not path:
            return None
        return path if os.path.isabs(path) else os.path.join(paths.REPO_DIR, path)

    @property
    def config_path(self) -> str | None:
        return self.resolve(self.config)

    @property
    def checkpoint_path(self) -> str | None:
        return self.resolve(self.checkpoint)


@dataclass(frozen=True)
class ExecutionSettings:
    timeout_seconds: float = 10.0
    row_cap: int = 500
    count_limit: int = 100_000


@dataclass(frozen=True)
class AmbiguitySettings:
    enabled: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    threshold: float = 0.84


@dataclass(frozen=True)
class DemoSettings:
    models: tuple[ModelSpec, ...] = ()
    num_candidates: int = 4
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)
    ambiguity: AmbiguitySettings = field(default_factory=AmbiguitySettings)

    def model(self, model_id: str) -> ModelSpec | None:
        return next((m for m in self.models if m.id == model_id), None)


def parse_settings(raw: dict[str, Any]) -> DemoSettings:
    """Build :class:`DemoSettings` from the parsed YAML, checking the model entries."""
    models = []
    seen = set()
    for entry in raw.get("models") or []:
        model_id = str(entry.get("id", ""))
        if not _ID.match(model_id):
            raise ValueError(f"demo config: invalid model id {model_id!r}")
        if model_id in seen:
            raise ValueError(f"demo config: duplicate model id {model_id!r}")
        seen.add(model_id)
        models.append(
            ModelSpec(
                id=model_id,
                name=str(entry.get("name") or model_id),
                description=str(entry.get("description") or ""),
                type=str(entry.get("type") or ""),
                config=entry.get("config"),
                checkpoint=entry.get("checkpoint"),
                trained_on=tuple(entry.get("trained_on") or ()),
                enabled=bool(entry.get("enabled", False)),
            )
        )

    execution = raw.get("execution") or {}
    ambiguity = raw.get("ambiguity") or {}
    num_candidates = int(raw.get("num_candidates", 4))
    if num_candidates < 1:
        raise ValueError("demo config: num_candidates must be at least 1")
    return DemoSettings(
        models=tuple(models),
        num_candidates=num_candidates,
        execution=ExecutionSettings(
            timeout_seconds=float(execution.get("timeout_seconds", 10.0)),
            row_cap=int(execution.get("row_cap", 500)),
            count_limit=int(execution.get("count_limit", 100_000)),
        ),
        ambiguity=AmbiguitySettings(
            enabled=bool(ambiguity.get("enabled", True)),
            embedding_model=str(ambiguity.get("embedding_model", AmbiguitySettings.embedding_model)),
            threshold=float(ambiguity.get("threshold", AmbiguitySettings.threshold)),
        ),
    )


def load_settings(path: str = DEFAULT_CONFIG_PATH) -> DemoSettings:
    with open(path, encoding="utf-8") as f:
        return parse_settings(yaml.safe_load(f) or {})
