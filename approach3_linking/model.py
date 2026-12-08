"""LinkingTextToSQL: approach 3 behind the shared TextToSQLModel interface.

    import yaml
    from approach3_linking.model import LinkingTextToSQL

    config = yaml.safe_load(open("configs/linking_spiderbird_qwen05b.yaml"))
    model = LinkingTextToSQL(config)
    model.predict("How many singers are there?", "concert_singer")
    # -> ["SELECT count(*) FROM singer"]

``predict`` runs both stages: the classifier scores every table and column of the database,
``prune.pick`` keeps the relevant ones (config ``pruning:``), and the generator writes SQL from
the question and the pruned schema. With ``inference.schema: full`` the classifier is skipped
and the whole schema is used (the ablation).
"""

from __future__ import annotations

from collections.abc import Mapping

from approach3_linking.generator import Generator, build_messages, schema_text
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
            default ``Generator.from_config(config)``.
    """

    def __init__(self, config: Mapping, dataset: str | None = None, split: str = "dev",
                 scorer=None, generator=None):
        self.config = config
        self.pruning = config.get("pruning") or {}
        self.schema_options = config.get("schema") or {}
        self.mode = (config.get("inference") or {}).get("schema", "linked")
        if self.mode not in ("linked", "full"):
            raise ValueError("model.py supports inference.schema linked or full, not " + self.mode)
        self.dataset = dataset or config["dataset"]
        self.split = split
        self.schemas = load_schemas(paths.tables_json(self.dataset, split))
        self.scorer = scorer
        if self.scorer is None and self.mode == "linked":
            self.scorer = _classifier_scorer(config["classifier"]["checkpoint"])
        self.generator = generator or Generator.from_config(config)

    def schema_for(self, question: str, db_id: str, evidence: str | None = None) -> str:
        """The schema text the generator sees for this question."""
        schema = self.schemas[db_id]
        subset = None
        if self.mode == "linked":
            scores = self.scorer(question, evidence, schema)
            subset = pick(scores, schema, self.pruning.get("tau_t", 0.02), self.pruning.get("tau_c", 0.01),
                          bridge=self.pruning.get("bridge", True))
        return schema_text(schema, subset, self.schema_options,
                           db_path=paths.db_path(self.dataset, db_id, self.split))

    def predict(self, question: str, db_id: str, evidence: str | None = None,
                num_candidates: int = 1) -> list[str]:
        """SQL candidates for one question, best first (see TextToSQLModel.predict)."""
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        messages = build_messages(question, self.schema_for(question, db_id, evidence), evidence)
        return self.generator.generate([messages], num_candidates)[0]


def _classifier_scorer(checkpoint: str):
    """Scoring function backed by a trained classifier checkpoint."""
    from approach3_linking.classifier import load_classifier, score_rows

    tokenizer, model = load_classifier(checkpoint)

    def score(question: str, evidence: str | None, schema: Schema) -> dict[str, float]:
        row = {"question": question, "evidence": evidence, "db_id": schema.db_id}
        return score_rows(model, tokenizer, [row], {schema.db_id: schema})[0]

    return score
