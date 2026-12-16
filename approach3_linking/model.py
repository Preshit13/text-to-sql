"""LinkingTextToSQL: approach 3 behind the shared TextToSQLModel interface.

    import yaml
    from approach3_linking.model import LinkingTextToSQL

    config = yaml.safe_load(open("configs/linking_spiderbird_harsh.yaml"))   # Harsh's checkpoints
    model = LinkingTextToSQL(config)
    model.predict("How many singers are there?", "concert_singer")
    # -> ["SELECT count(*) FROM singer"]

``predict`` runs both stages: the classifier scores every table and column of the database,
``prune.pick`` keeps the relevant ones (config ``pruning:``), and the generator writes SQL from
the question and the pruned schema. With ``inference.schema: full`` the classifier is skipped
and the whole schema is used (the ablation).

``generator.prompt_format`` picks the prompt the generator was trained with: ``repo`` (this
folder's ``generator.py``) or ``harsh`` (Harsh's trained checkpoints, see
``configs/linking_spiderbird_harsh.yaml``).

``repair`` lets the shared self-correction loop (``shared/self_correction.py``) re-prompt the
model with its failed query and the error. ``linked_tables`` tells the demo which tables the
linker kept.
"""

from __future__ import annotations

from collections.abc import Mapping

from approach3_linking.generator import PromptBuilder, correction_messages, load_generator
from approach3_linking.prune import pick
from common import paths
from common.interface import TextToSQLModel
from common.schema import Schema, load_schemas


class LinkingTextToSQL(TextToSQLModel):
    """Classifier + pruning + generator.

    Args:
        config: An approach 3 experiment config (``configs/linking_*.yaml``).
        dataset: Dataset whose schemas (tables.json) to use; default the config's.
        split: Split whose tables.json to use (Spider test and BIRD train/dev differ). Default "dev".
        scorer: Optional function ``(question, evidence, schema) -> {key: probability}``;
            default the trained classifier from ``classifier.checkpoint``.
        generator: Optional object with ``generate(messages_list, num_candidates)``;
            default the generator the config names (see ``generator.load_generator``).
    """

    def __init__(self, config: Mapping, dataset: str | None = None, split: str = "dev",
                 scorer=None, generator=None):
        self.config = config
        self.pruning = config.get("pruning") or {}
        self.mode = (config.get("inference") or {}).get("schema", "linked")
        if self.mode not in ("linked", "full"):
            raise ValueError("model.py supports inference.schema linked or full, not " + self.mode)
        self.dataset = dataset or config["dataset"]
        self.split = split
        self.schemas = load_schemas(paths.tables_json(self.dataset, split))
        self.prompts = PromptBuilder(config, self.dataset, split)
        self.scorer = scorer
        if self.scorer is None and self.mode == "linked":
            self.scorer = _classifier_scorer(config["classifier"]["checkpoint"])
        self.generator = generator or load_generator(config)

    def subset_for(self, question: str, db_id: str, evidence: str | None = None) -> dict[str, list[str]] | None:
        """The kept ``{table: [columns]}``, or None when the whole schema is used."""
        if self.mode == "full":
            return None
        schema = self.schemas[db_id]
        return pick(self.scorer(question, evidence, schema), schema, self.pruning.get("tau_t", 0.02),
                    self.pruning.get("tau_c", 0.01), bridge=self.pruning.get("bridge", True))

    def linked_tables(self, question: str, db_id: str, evidence: str | None = None) -> list[str]:
        """Names of the tables the generator sees (all of them with the full schema)."""
        subset = self.subset_for(question, db_id, evidence)
        return [t.name for t in self.schemas[db_id].tables] if subset is None else list(subset)

    def schema_for(self, question: str, db_id: str, evidence: str | None = None) -> str:
        """The schema text the generator sees for this question."""
        return self.prompts.schema(self.schemas[db_id], self.subset_for(question, db_id, evidence))

    def _messages(self, question: str, db_id: str, evidence: str | None) -> list[dict]:
        return self.prompts.messages(question, self.schema_for(question, db_id, evidence), evidence)

    def predict(self, question: str, db_id: str, evidence: str | None = None,
                num_candidates: int = 1) -> list[str]:
        """SQL candidates for one question, best first (see TextToSQLModel.predict)."""
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        return self.generator.generate([self._messages(question, db_id, evidence)], num_candidates)[0]

    def repair(self, question: str, db_id: str, failed_sql: str, error: str | None,
               evidence: str | None = None) -> str:
        """Ask the generator to fix a query that failed. Returns one SQL string."""
        messages = correction_messages(self._messages(question, db_id, evidence), failed_sql, error or "")
        return self.generator.generate([messages], 1)[0][0]


def _classifier_scorer(checkpoint: str):
    """Scoring function backed by a trained classifier checkpoint."""
    from approach3_linking.classifier import load_classifier, score_rows

    tokenizer, model = load_classifier(checkpoint)

    def score(question: str, evidence: str | None, schema: Schema) -> dict[str, float]:
        row = {"question": question, "evidence": evidence, "db_id": schema.db_id}
        return score_rows(model, tokenizer, [row], {schema.db_id: schema})[0]

    return score
