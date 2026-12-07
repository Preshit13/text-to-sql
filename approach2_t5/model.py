"""T5TextToSQL: the approach 2 model behind the shared TextToSQLModel interface.

    from approach2_t5.model import T5TextToSQL
    from approach2_t5.preprocess import load_config

    model = T5TextToSQL("outputs/t5_spider_base/best", load_config("configs/t5_spider_base.yaml"))
    model.predict("How many singers are there?", "concert_singer")
    # -> ["SELECT count(*) FROM singer"]

The input is built exactly as in training: preprocess.format_input with the
config's ``schema:`` options. Without retrieval, the schema text of each db_id
is built once and cached. With the config's ``retrieval:`` section enabled,
tables are selected per question by preprocess.RetrievalInputs, the same class
build_examples uses for training. Decoding is beam search with ``num_beams = max(config num_beams,
num_candidates)``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from approach2_t5.modeling import DECODE_KWARGS, load_tokenizer_and_model
from approach2_t5.preprocess import (
    RetrievalInputs,
    RetrievalOptions,
    SchemaOptions,
    SchemaTextBuilder,
    format_input,
)
from common.interface import TextToSQLModel


class T5TextToSQL(TextToSQLModel):
    """A fine-tuned T5 checkpoint (saved by approach2_t5.train) plus its experiment config.

    Args:
        checkpoint: Directory of a saved checkpoint, e.g. outputs/<experiment>/best.
            The tokenizer is loaded from the same directory.
        config: The experiment config the checkpoint was trained with. Its
            ``schema:`` options and ``training.max_*_length`` are used, so
            inputs match training.
        dataset: Dataset whose schemas (tables.json) to use; default the config's.
        split: Split whose tables.json to use (only Spider test and BIRD
            train/dev differ). Default "dev".
        device: "cuda", "cpu", ...; default cuda if available.
        batch_size: Questions per generate() call in predict_batch.
        embedder: Retrieval only: the embedder for table retrieval (default
            a SentenceTransformerEmbedder for ``retrieval.embedding_model``).
    """

    def __init__(
        self,
        checkpoint: str,
        config: Mapping[str, Any],
        dataset: str | None = None,
        split: str = "dev",
        device: str | None = None,
        batch_size: int = 16,
        embedder=None,
    ):
        import torch

        self.config = config
        training = config.get("training") or {}
        inference = config.get("inference") or {}
        self.max_input_length = int(training.get("max_input_length", 512))
        self.max_target_length = int(training.get("max_target_length", 256))
        self.num_beams = int(inference.get("num_beams", 1))
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer, self.model = load_tokenizer_and_model(checkpoint)
        self.model.to(self.device)
        self.model.eval()
        dataset = dataset or config["dataset"]
        # Caches the serialized schema per db_id.
        self.schema_text = SchemaTextBuilder(dataset, split, SchemaOptions.from_config(config))
        self.retrieval = None
        if RetrievalOptions.from_config(config).enabled:
            self.retrieval = RetrievalInputs(dataset, split, config, self.tokenizer, embedder)

    def build_input(self, question: str, db_id: str, evidence: str | None = None) -> str:
        return self.build_inputs([{"question": question, "db_id": db_id, "evidence": evidence}])[0]

    def build_inputs(self, examples: Sequence[Mapping[str, Any]]) -> list[str]:
        """Model inputs for many questions, built as in training."""
        if self.retrieval is not None:
            return self.retrieval.build(examples)
        return [
            format_input(e["question"], e["db_id"], self.schema_text(e["db_id"]), e.get("evidence"))
            for e in examples
        ]

    def predict(
        self,
        question: str,
        db_id: str,
        evidence: str | None = None,
        num_candidates: int = 1,
    ) -> list[str]:
        """SQL candidates for one question, best first (see TextToSQLModel.predict)."""
        example = {"question": question, "db_id": db_id, "evidence": evidence}
        return self.predict_batch([example], num_candidates=num_candidates)[0]

    def predict_batch(
        self,
        examples: Sequence[Mapping[str, Any]],
        num_candidates: int = 1,
        batch_size: int | None = None,
    ) -> list[list[str]]:
        """predict() for many questions at once.

        Args:
            examples: Dicts with ``question``, ``db_id`` and optionally
                ``evidence`` (rows of the shared JSONL format work as is).
            num_candidates: Candidates per question, at least 1.
            batch_size: Questions per generate() call; default the constructor's.

        Returns:
            One list of ``num_candidates`` SQL strings per example, in input
            order, each best first.
        """
        import torch

        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        batch_size = batch_size or self.batch_size
        num_beams = max(self.num_beams, num_candidates)
        texts = self.build_inputs(examples)

        # Similar lengths in a batch means less padding; results go back in input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        results: list[list[str]] = [[] for _ in texts]
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            encoded = self.tokenizer(
                [texts[i] for i in batch_ids],
                max_length=self.max_input_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                output = self.model.generate(
                    **encoded,
                    num_beams=num_beams,
                    num_return_sequences=num_candidates,
                    max_new_tokens=self.max_target_length,
                    do_sample=False,
                    early_stopping=num_beams > 1,
                )
            decoded = [s.strip() for s in self.tokenizer.batch_decode(output, **DECODE_KWARGS)]
            # generate returns num_candidates sequences per input, grouped, best first.
            for k, i in enumerate(batch_ids):
                results[i] = decoded[k * num_candidates : (k + 1) * num_candidates]
        return results
