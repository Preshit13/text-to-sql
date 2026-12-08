"""Stage 2: DPO on top of the SFT model.

For each pair the loss pushes the model to make the preferred SQL more likely than the
rejected one, measured against the frozen SFT model (the reference):

  loss = -log sigmoid( beta * [ (logp(chosen) - ref_logp(chosen)) - (logp(rejected) - ref_logp(rejected)) ] )

--sft_weight w adds w times the normal SFT loss on the preferred SQL.

The SFT adapter is merged into the base model and a new LoRA adapter is trained on top.
Turning the new adapter off gives back exactly the reference, so there is no second
copy of the model in memory.

  python -m approach1_qwen.train_dpo --sft sft_all --pairs pairs_all --out dpo_all
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from common import paths
from common.io_utils import read_jsonl
from approach1_qwen.data import prompt_for, token_batches
from approach1_qwen.modeling import CKPT_DIR, OUT_DIR, load_model, load_tokenizer, target_token_logprobs
from approach1_qwen.prompt import END

ap = argparse.ArgumentParser()
ap.add_argument("--sft", default="sft_all")
ap.add_argument("--pairs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--sft_weight", type=float, default=0.0,
                help="weight of the normal SFT loss on the preferred SQL, 0 is plain DPO")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--max_tokens", type=int, default=7000, help="tokens per batch, counting chosen and rejected")
ap.add_argument("--max_len", type=int, default=3000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
torch.manual_seed(args.seed)

tok = load_tokenizer()
data = {}
for name in ["spider_train", "bird_train"]:
    data.update({r["id"]: r for r in read_jsonl(paths.jsonl_path(*name.split("_")))})
pairs = read_jsonl(os.path.join(OUT_DIR, args.pairs + ".jsonl"))

# one pair = two sequences with the same prompt
examples = []
for p in pairs:
    prompt = tok(prompt_for(tok, data[p["id"]]), add_special_tokens=False)["input_ids"]
    c = tok(p["chosen"] + END, add_special_tokens=False)["input_ids"]
    r = tok(p["rejected"] + END, add_special_tokens=False)["input_ids"]
    if len(prompt) + max(len(c), len(r)) <= args.max_len:
        examples.append((prompt, c, r))
print("pairs: %d (skipped %d too long)" % (len(examples), len(pairs) - len(examples)))

model = load_model([args.sft])
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

# two sequences per pair, so its length counts twice
lengths = [2 * (len(p) + max(len(c), len(r))) for p, c, r in examples]
total = len(token_batches(lengths, args.max_tokens, 16, False)) * args.epochs
warmup = max(1, int(0.1 * total))   # 10% linear warmup, cosine decay after
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))


def make_batch(batch):
    """Chosen sequences first, then the rejected ones in the same order. Right padded, labels are
    -100 on the prompt part."""
    seqs = [examples[i][0] + examples[i][1] for i in batch] + [examples[i][0] + examples[i][2] for i in batch]
    plens = [len(examples[i][0]) for i in batch] * 2
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id)
    labels = torch.full((len(seqs), n), -100)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for j, (s, pl) in enumerate(zip(seqs, plens)):
        ids[j, :len(s)] = torch.tensor(s)
        labels[j, pl:len(s)] = torch.tensor(s[pl:])
        mask[j, :len(s)] = 1
    return ids.cuda(), mask.cuda(), labels.cuda()


model.train()
step, start, log = 0, time.time(), []
run_loss, run_acc = 0.0, 0.0
for epoch in range(args.epochs):
    for batch in token_batches(lengths, args.max_tokens, 16, True, seed=args.seed + epoch):
        ids, mask, labels = make_batch(batch)
        k = len(batch)
        # reference log-probs: same model with the new adapter disabled, which is the SFT model
        with torch.no_grad(), model.disable_adapter():
            ref = target_token_logprobs(model, ids, mask, labels).sum(1)
        tok_logp = target_token_logprobs(model, ids, mask, labels)
        pol = tok_logp.sum(1)
        # first k rows are the chosen queries, last k the rejected ones
        margin = (pol[:k] - ref[:k]) - (pol[k:] - ref[k:])
        loss = -F.logsigmoid(args.beta * margin).mean()
        if args.sft_weight > 0:
            # DPO only looks at the gap between the two queries, so it can push both
            # probabilities down and then the model forgets when to stop. this term
            # keeps the preferred SQL likely (mean NLL per token)
            n_tokens = (labels[:k, 1:] != -100).sum()
            loss = loss + args.sft_weight * (-tok_logp[:k].sum() / n_tokens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        run_loss += loss.item()
        run_acc += (margin > 0).float().mean().item()
        if step % 25 == 0:
            print("epoch %d step %d/%d loss %.4f  pairs moved the right way %.2f  (%.0f min)"
                  % (epoch + 1, step, total, run_loss / 25, run_acc / 25, (time.time() - start) / 60), flush=True)
            log.append({"step": step, "loss": run_loss / 25, "margin_positive": run_acc / 25})
            run_loss, run_acc = 0.0, 0.0

out_dir = os.path.join(CKPT_DIR, args.out)
model.save_pretrained(out_dir)
info = dict(vars(args), pairs_used=len(examples), steps=step, train_minutes=round((time.time() - start) / 60, 1),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), loss_log=log)
with open(os.path.join(out_dir, "train_info.json"), "w") as f:
    json.dump(info, f, indent=1)
print("saved", out_dir, {k: v for k, v in info.items() if k != "loss_log"})
