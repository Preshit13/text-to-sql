"""Shared inference interface for all text-to-SQL approaches.

Every approach (Qwen SFT+DPO, T5, schema linking + generator) must provide a
subclass of :class:`TextToSQLModel`. The evaluation harness, the shared
components (retrieval, self-correction, ambiguity check), and the demo app
call models only through this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TextToSQLModel(ABC):
    """Abstract base class for a text-to-SQL model.

    Subclasses take care of their own model loading, schema serialization,
    and decoding. To callers, a model is just a function from a question
    (plus a database id) to SQL strings.
    """

    @abstractmethod
    def predict(
        self,
        question: str,
        db_id: str,
        evidence: str | None = None,
        num_candidates: int = 1,
    ) -> list[str]:
        """Generate SQL queries for a natural-language question.

        Args:
            question: The natural-language question.
            db_id: The id of the target database, as it appears in the
                dataset (e.g. the Spider/BIRD ``db_id`` field). The
                implementation uses it to look up the schema and, if
                needed, the database file.
            evidence: Optional external knowledge hint. BIRD supplies one
                for each question; for Spider it is ``None``.
            num_candidates: How many SQL candidates to return. Must be at
                least 1.

        Returns:
            A list of SQL query strings, ordered from most to least
            preferred by the model, with at most ``num_candidates``
            entries. The first entry is the model's main prediction.
            Each entry is a single, complete SQL statement with no
            surrounding text or markdown.
        """
        raise NotImplementedError
