"""Stage 1: supervised fine-tuning of Qwen3-1.7B with LoRA.

The model gets the prompt and learns to write the gold SQL. Loss is on the SQL
tokens only, the prompt is masked out.

  python -m approach1_qwen.train_sft --train spider_train --out sft_spider
  python -m approach1_qwen.train_sft --train spider_train --out sft_small --limit 200 --epochs 1
"""
import argparse
import json
import math
import os
import time

import torch
from peft import LoraConfig, get_peft_model

from approach1_qwen.data import load_examples, prompt_for, token_batches
from approach1_qwen.modeling import CKPT_DIR, load_model, load_tokenizer, target_token_logprobs
from approach1_qwen.prompt import END

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="spider_train")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--max_tokens", type=int, default=7000,
                help="tokens per batch after padding. 7000 takes about 37 GB so it needs a 48 GB GPU")
ap.add_argument("--max_len", type=int, default=3000, help="skip training examples longer than this")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--fold", type=int, default=None, help="databases in this fold are left out of training")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
torch.manual_seed(args.seed)

tok = load_tokenizer()
rows = load_examples(args.train, limit=args.limit, fold=args.fold, in_fold=False, seed=args.seed)

# prompt tokens get label -100 so the loss ignores them
examples = []
for r in rows:
    p = tok(prompt_for(tok, r), add_special_tokens=False)["input_ids"]
    t = tok(" ".join(r["gold_sql"].split()) + END, add_special_tokens=False)["input_ids"]
    if len(p) + len(t) <= args.max_len:
        examples.append((p + t, [-100] * len(p) + t))
print("training examples: %d (skipped %d too long)" % (len(examples), len(rows) - len(examples)))

model = load_model()
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable parameters: %.1f M" % (trainable / 1e6))

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
lengths = [len(e[0]) for e in examples]
steps_per_epoch = len(token_batches(lengths, args.max_tokens, 32, False))
total = steps_per_epoch * args.epochs
warmup = max(1, int(0.05 * total))


def lr_at(step):
    # linear warmup, then cosine decay
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

model.train()
step, start, log = 0, time.time(), []
for epoch in range(args.epochs):
    running = 0.0
    for b, batch in enumerate(token_batches(lengths, args.max_tokens, 32, True, seed=args.seed + epoch)):
        n = max(lengths[i] for i in batch)
        # right padding here, left padding is only for generation
        ids = torch.full((len(batch), n), tok.pad_token_id)
        labels = torch.full((len(batch), n), -100)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for j, i in enumerate(batch):
            x, y = examples[i]
            ids[j, :len(x)] = torch.tensor(x)
            labels[j, :len(y)] = torch.tensor(y)
            mask[j, :len(x)] = 1
        labels = labels.cuda()
        logp = target_token_logprobs(model, ids.cuda(), mask.cuda(), labels)
        loss = -logp.sum() / (labels[:, 1:] != -100).sum()   # mean over SQL tokens
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        running += loss.item()
        if (b + 1) % 20 == 0:
            print("epoch %d step %d/%d loss %.4f  (%.0f min)" % (epoch + 1, step, total, running / 20,
                                                                (time.time() - start) / 60), flush=True)
            log.append({"step": step, "loss": running / 20})
            running = 0.0

out_dir = os.path.join(CKPT_DIR, args.out)
model.save_pretrained(out_dir)
info = dict(vars(args), examples=len(examples), trainable_parameters=trainable, steps=step,
            train_minutes=round((time.time() - start) / 60, 1),
            peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), loss_log=log)
with open(os.path.join(out_dir, "train_info.json"), "w") as f:
    json.dump(info, f, indent=1)
print("saved", out_dir, {k: v for k, v in info.items() if k != "loss_log"})
