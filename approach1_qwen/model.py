"""QwenTextToSQL: approach 1 behind the shared TextToSQLModel interface.

    import yaml
    from approach1_qwen.model import QwenTextToSQL

    config = yaml.safe_load(open("configs/qwen_spiderbird_sft_dpo.yaml"))
    model = QwenTextToSQL(config)
    model.predict("How many singers do we have?", "concert_singer")
    # -> ["SELECT count(*) FROM singer"]

The first candidate is always the greedy answer. Extra candidates are samples.
repair() is what the self-correction loop (shared/self_correction.py) calls.
"""
from approach1_qwen.prompt import build_correction_prompt, build_prompt
from approach1_qwen.schema import load_schemas, schema_text
from common.interface import TextToSQLModel


def find_db(db_id):
    """tables.json entry for a db_id. predict() isn't told the dataset, so try each one."""
    for dataset, split in [("spider", "dev"), ("bird", "dev"), ("bird", "train"), ("spider", "test")]:
        try:
            schemas = load_schemas(dataset, split)
        except FileNotFoundError:
            continue
        if db_id in schemas:
            return schemas[db_id]
    raise KeyError("unknown database " + db_id)


class QwenTextToSQL(TextToSQLModel):
    """Qwen3-1.7B with the SFT and DPO adapters merged in.

    config is a configs/qwen_*.yaml dict. Only model_checkpoint, adapters and inference are read.
    tokenizer, model and generate can be passed in by tests so nothing is downloaded.
    """

    def __init__(self, config, tokenizer=None, model=None, generate=None):
        inference = config.get("inference") or {}
        self.temperature = inference.get("sample_temperature", 0.8)
        self.max_new_tokens = inference.get("max_new_tokens", 300)
        if tokenizer is None or model is None or generate is None:
            # imported here so the rest of the file works without torch
            from approach1_qwen.generate import generate_sql
            from approach1_qwen.modeling import load_model, load_tokenizer
            base = config.get("model_checkpoint")
            tokenizer = tokenizer or load_tokenizer(base)
            model = model or load_model(config.get("adapters") or [], base).eval()
            generate = generate or generate_sql
        self.tok, self.model, self.generate = tokenizer, model, generate

    def _run(self, prompt, num_candidates):
        sqls = self.generate(self.model, self.tok, [prompt], max_new_tokens=self.max_new_tokens)[0]
        if num_candidates > 1:
            import torch
            torch.manual_seed(0)   # so the extra samples are the same every time
            extra = self.generate(self.model, self.tok, [prompt], num_candidates - 1, temperature=self.temperature,
                                  max_new_tokens=self.max_new_tokens)[0]
            sqls = sqls + [s for s in extra if s not in sqls]
        return sqls[:num_candidates]

    def predict(self, question, db_id, evidence=None, num_candidates=1):
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        prompt = build_prompt(self.tok, question, schema_text(find_db(db_id)), evidence)
        return self._run(prompt, num_candidates)

    def repair(self, question, db_id, failed_sql, error, evidence=None):
        """Ask the model to fix a query that failed. Returns one SQL string."""
        prompt = build_correction_prompt(self.tok, question, schema_text(find_db(db_id)), evidence, failed_sql, error or "")
        return self._run(prompt, 1)[0]
