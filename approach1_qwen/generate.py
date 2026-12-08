"""Generate SQL for every question of a dataset split.

  python -m approach1_qwen.generate --data spider_dev --out base_spider_dev            # untrained Qwen
  python -m approach1_qwen.generate --data spider_dev --adapters sft_spider --out sft_spider_dev
  python -m approach1_qwen.generate --data spider_train --adapters sft_fold0 --fold 0 \
         --num_candidates 8 --temperature 1.0 --out cands_spider_fold0      # candidates for DPO

Output goes to outputs/approach1/<out>.jsonl with id, pred_sql and candidates (all the samples).
"""
import argparse
import os
import time

import torch

from common.io_utils import write_jsonl
from approach1_qwen.data import load_examples, prompt_for, token_batches
from approach1_qwen.modeling import OUT_DIR, load_model, load_tokenizer
from approach1_qwen.prompt import extract_sql


def generate_sql(model, tok, prompts, num_candidates=1, temperature=0.0, max_new_tokens=300, max_tokens=24000):
    """One list of SQL strings per prompt. temperature 0 means greedy."""
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    lengths = [len(e) + max_new_tokens for e in enc]
    results = [None] * len(prompts)
    # every prompt is repeated num_candidates times inside generate, so shrink the batch
    budget = max_tokens // max(1, num_candidates)
    batches = token_batches(lengths, budget, 64, False)
    for b, batch in enumerate(batches):
        if b % 20 == 0 and len(batches) > 1:
            print("batch %d of %d" % (b, len(batches)), flush=True)
        n = max(len(enc[i]) for i in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for j, i in enumerate(batch):   # pad on the left so the prompt ends right where generation starts
            ids[j, n - len(enc[i]):] = torch.tensor(enc[i])
            mask[j, n - len(enc[i]):] = 1
        kw = dict(do_sample=False)
        if temperature > 0:
            kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                      num_return_sequences=num_candidates)
        with torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, **kw)
        # out[:, n:] cuts off the prompt
        texts = tok.batch_decode(out[:, n:], skip_special_tokens=True)
        k = len(texts) // len(batch)
        for j, i in enumerate(batch):
            results[i] = [extract_sql(t) for t in texts[j * k:(j + 1) * k]]
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapters", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_candidates", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None, help="only questions on databases in this fold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=24000, help="tokens per batch, summed over all candidates")
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--shard", default=None, help="i/n = every n-th question starting at i (to split the work over GPUs)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    tok = load_tokenizer()
    model = load_model([a for a in args.adapters.split(",") if a]).eval()
    rows = load_examples(args.data, limit=args.limit, fold=args.fold, in_fold=True)
    if args.shard:
        i, n = [int(x) for x in args.shard.split("/")]
        rows = rows[i::n]
    start = time.time()
    sqls = generate_sql(model, tok, [prompt_for(tok, r) for r in rows], args.num_candidates, args.temperature,
                        max_new_tokens=args.max_new_tokens, max_tokens=args.max_tokens)
    out = [{"id": r["id"], "pred_sql": s[0], "candidates": s} for r, s in zip(rows, sqls)]
    path = os.path.join(OUT_DIR, args.out + ".jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_jsonl(path, out)
    print("wrote %d predictions to %s in %.1f min" % (len(out), path, (time.time() - start) / 60))
    for o in out[:3]:
        print("  ", o["pred_sql"])
