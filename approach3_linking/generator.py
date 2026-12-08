"""Approach 3, stage 2: the SQL generator.

A small instruction-tuned code model (``Qwen/Qwen2.5-Coder-0.5B-Instruct``) fine-tuned with LoRA
to write one SQLite query from the question, the (pruned) schema, and BIRD's evidence. The
schema text comes from ``common.schema.serialize_schema`` with the config's ``schema:``
options, so every approach sees the same format.

The method and settings follow Harsh's generator (2026-12-05), which reused his approach 1
training code. This is a standalone version for the repo: the prompt and schema format are
the repo's own, so Harsh's trained adapters do not plug in as is, and the reported numbers
come from his runs until this one is trained (GPU, about 10 minutes on an A10G).

    python -m approach3_linking.generator train --config configs/linking_spiderbird_qwen05b.yaml
    python -m approach3_linking.generator predict --config configs/linking_spiderbird_qwen05b.yaml \
        --data spider_dev --scores outputs/approach3/link_spider_dev.jsonl --out outputs/approach3/linked__spider_dev.jsonl

Training schemas (``generator.train_schema``): ``noise`` = gold tables and columns plus 0 to 2
random extra tables and 1 to 4 random extra columns per table, so the generator learns to
ignore extras; ``gold`` = only gold; ``full`` = the whole schema (the ablation).
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from collections.abc import Mapping, Sequence

from approach3_linking.labels import extract_links
from common.schema import Schema, serialize_schema

SYSTEM_PROMPT = "You are an SQLite expert. Answer with one SQLite query and nothing else."
SCHEMA_OPTIONS = ("include_types", "include_keys", "sample_values", "lowercase")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def gold_subset(sql: str, schema: Schema) -> dict[str, list[str]]:
    """The tables and columns the gold SQL uses, as ``{table: [columns]}`` in schema order."""
    links = extract_links(sql, schema)
    used = set(links.columns)
    return {t: [c.name for c in schema.table(t).columns if (t, c.name) in used] for t in links.tables}


def training_subset(sql: str, schema: Schema, mode: str, rng: random.Random) -> dict[str, list[str]] | None:
    """The schema subset one training example shows (None means the whole schema)."""
    if mode == "full":
        return None
    subset = gold_subset(sql, schema)
    if mode == "gold":
        return subset
    if mode != "noise":
        raise ValueError("unknown train_schema " + mode)
    others = [t.name for t in schema.tables if t.name not in subset]
    for name in rng.sample(others, min(len(others), rng.randint(0, 2))):
        subset[name] = []
    for name, columns in subset.items():
        extra = [c.name for c in schema.table(name).columns if c.name not in columns]
        columns += rng.sample(extra, min(len(extra), rng.randint(1, 4)))
    # back to schema order inside each table
    return {t: [c.name for c in schema.table(t).columns if c.name in cols] for t, cols in subset.items()}


def schema_text(schema: Schema, subset: Mapping[str, Sequence[str]] | None, options: Mapping, db_path=None) -> str:
    """Serialized schema with the config's ``schema:`` options."""
    kwargs = {k: options[k] for k in SCHEMA_OPTIONS if k in options}
    if kwargs.get("sample_values"):
        kwargs["db_path"] = db_path
    return serialize_schema(schema, subset=subset, **kwargs)


def build_messages(question: str, schema: str, evidence: str | None = None) -> list[dict[str, str]]:
    """Chat messages for one question (without the answer)."""
    user = f"Database schema:\n{schema}\n\nQuestion: {question}"
    if evidence:
        user += f"\nHint: {evidence}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_sql(text: str) -> str:
    """The SQL query in a model output: strips markdown fences and keeps the first statement."""
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)(?:```|$)", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1)
    text = text.strip().split(";")[0]
    return " ".join(text.split())


def tokenize_example(tokenizer, messages: list[dict], sql: str, max_length: int) -> dict | None:
    """Token ids for prompt + answer; the loss is only on the answer (prompt labels are -100).

    Returns None when the example is longer than ``max_length``.
    """
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(sql + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    if len(ids) > max_length:
        return None
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _batches(examples, batch_size, pad_id):
    import torch

    for b in range(0, len(examples), batch_size):
        chunk = examples[b:b + batch_size]
        width = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), width), pad_id)
        labels = torch.full((len(chunk), width), -100)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, e in enumerate(chunk):
            n = len(e["input_ids"])
            ids[i, :n] = torch.tensor(e["input_ids"])
            labels[i, :n] = torch.tensor(e["labels"])
            mask[i, :n] = 1
        yield ids, labels, mask


def train(config: Mapping, limit: int | None = None) -> str:
    """LoRA fine-tuning of the base model. Returns the adapter folder."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from approach3_linking.classifier import load_split

    g = config["generator"]
    seed = config.get("seed", 42)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(g["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples, skipped = [], 0
    for name in config["train_data"]:
        rows, schemas = load_split(name)
        for row in rows[:limit] if limit else rows:
            schema = schemas[row["db_id"]]
            try:
                subset = training_subset(row["gold_sql"], schema, g.get("train_schema", "noise"), rng)
            except ValueError:
                skipped += 1
                continue
            messages = build_messages(row["question"], schema_text(schema, subset, config.get("schema") or {}),
                                      row.get("evidence"))
            ex = tokenize_example(tokenizer, messages, row["gold_sql"].strip(), g.get("max_length", 1024))
            if ex is None:
                skipped += 1
            else:
                examples.append(ex)
    print("training examples %d, skipped %d (unparsable or too long)" % (len(examples), skipped))

    device = _device()
    model = AutoModelForCausalLM.from_pretrained(g["base_model"])
    lora = LoraConfig(r=g.get("lora_r", 64), lora_alpha=g.get("lora_alpha", 128),
                      lora_dropout=g.get("lora_dropout", 0.05), target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora).to(device).train()
    model.print_trainable_parameters()

    batch, accum, epochs = g.get("batch_size", 8), g.get("gradient_accumulation_steps", 1), g.get("epochs", 3)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=g.get("learning_rate", 2e-4))
    total = max(1, (len(examples) // (batch * accum) + 1) * epochs)
    warmup = max(1, total // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / total))
    step, start = 0, time.time()
    for epoch in range(epochs):
        rng.shuffle(examples)
        for k, (ids, labels, mask) in enumerate(_batches(examples, batch, tokenizer.pad_token_id)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            (loss / accum).backward()
            if (k + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 100 == 0:
                    print("epoch %d step %d/%d loss %.4f (%.0f min)" % (
                        epoch + 1, step, total, loss.item(), (time.time() - start) / 60), flush=True)
    out = g["checkpoint"]
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print("saved", out, "after %.1f min" % ((time.time() - start) / 60))
    return out


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


class Generator:
    """The base model with a trained LoRA adapter (or none, for a quick test).

    Args:
        base_model: Hugging Face id or local folder of the base model.
        adapter: Folder written by ``train``; None uses the base model alone.
        max_new_tokens: Longest SQL to generate, in tokens.
        temperature: Sampling temperature for candidates after the first (greedy) one.
    """

    def __init__(self, base_model: str, adapter: str | None = None, max_new_tokens: int = 256,
                 temperature: float = 0.7, device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or _device()
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or base_model)
        self.tokenizer.padding_side = "left"   # generation continues on the right
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(base_model)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @classmethod
    def from_config(cls, config: Mapping, adapter: str | None = "from config") -> "Generator":
        g, inference = config["generator"], config.get("inference") or {}
        return cls(g["base_model"], g.get("checkpoint") if adapter == "from config" else adapter,
                   inference.get("max_new_tokens", 256), inference.get("temperature", 0.7))

    def _generate(self, prompts: list[str], **kwargs) -> list[str]:
        import torch

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tokenizer.pad_token_id, **kwargs)
        texts = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [extract_sql(t) for t in texts]

    def generate(self, messages: Sequence[list[dict]], num_candidates: int = 1, seed: int = 0) -> list[list[str]]:
        """SQL candidates per prompt: the greedy query first, then distinct samples."""
        import torch

        prompts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        results = [[sql] for sql in self._generate(prompts, do_sample=False)]
        if num_candidates > 1:
            torch.manual_seed(seed)
            k = num_candidates - 1
            samples = self._generate(prompts, do_sample=True, temperature=self.temperature, num_return_sequences=k)
            for i, cands in enumerate(results):
                for s in samples[i * k:(i + 1) * k]:
                    if s not in cands:
                        cands.append(s)
        return [c[:num_candidates] for c in results]


def predict(args: argparse.Namespace, config: Mapping) -> None:
    """Predictions file (id, pred_sql, candidates) for a split, with the config's inference schema."""
    from approach3_linking.classifier import load_split
    from approach3_linking.prune import pick
    from common.io_utils import read_jsonl, write_jsonl

    inference, pruning = config.get("inference") or {}, config.get("pruning") or {}
    mode = args.schema or inference.get("schema", "linked")
    rows, schemas = load_split(args.data)
    rows = rows[:args.limit] if args.limit else rows
    scores = {r["id"]: r["scores"] for r in read_jsonl(args.scores)} if mode == "linked" else {}
    if mode == "linked" and not scores:
        raise SystemExit("--scores is needed for the linked schema")
    messages = []
    for row in rows:
        schema = schemas[row["db_id"]]
        if mode == "linked":
            subset = pick(scores[row["id"]], schema, pruning.get("tau_t", 0.02), pruning.get("tau_c", 0.01),
                          bridge=pruning.get("bridge", True))
        elif mode == "oracle":
            subset = gold_subset(row["gold_sql"], schema)
        else:
            subset = None
        messages.append(build_messages(row["question"], schema_text(schema, subset, config.get("schema") or {}),
                                       row.get("evidence")))
    generator = Generator.from_config(config, adapter=args.adapter or "from config")
    n = args.num_candidates or inference.get("num_candidates", 1)
    out = []
    for b in range(0, len(rows), args.batch):
        cands = generator.generate(messages[b:b + args.batch], n)
        out += [{"id": r["id"], "pred_sql": c[0], "candidates": c} for r, c in zip(rows[b:b + args.batch], cands)]
        print("generated %d of %d" % (len(out), len(rows)), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, out)
    print("wrote", args.out)


def main(argv: list[str] | None = None) -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--limit", type=int, help="only the first N questions of each training split (smoke test)")
    p = sub.add_parser("predict")
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True, help="e.g. spider_dev")
    p.add_argument("--out", required=True)
    p.add_argument("--scores", help="classifier score file (needed for the linked schema)")
    p.add_argument("--schema", choices=["linked", "oracle", "full"], help="overrides inference.schema")
    p.add_argument("--adapter", help="overrides generator.checkpoint")
    p.add_argument("--num_candidates", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.command == "train":
        train(config, args.limit)
    else:
        predict(args, config)


if __name__ == "__main__":
    main()
