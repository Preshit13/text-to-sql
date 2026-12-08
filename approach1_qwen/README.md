# approach1_qwen/

Approach 1: **Qwen3-1.7B** (`Qwen/Qwen3-1.7B`), trained with supervised fine-tuning (SFT) and then Direct Preference Optimization (DPO) where the preference comes from running the queries. Owner: Harsh.

## Files

| File | What it does |
|------|--------------|
| `prompt.py` | The chat prompt (system line, schema, BIRD hint, question), the correction prompt, and `extract_sql`. |
| `schema.py` | Schema as `CREATE TABLE` lines plus one foreign key comment. Approach 1 keeps its own format because the trained adapters expect this exact text. |
| `data.py` | Loads the shared JSONL files, splits databases into 2 folds, and cuts batches by token count. |
| `modeling.py` | Loads the tokenizer and the base model with LoRA adapters merged in. Also the token log-prob function used by both losses. |
| `train_sft.py` | Stage 1. LoRA SFT, loss on the SQL tokens only. |
| `generate.py` | Writes predictions for a split, or several sampled candidates per question. |
| `build_dpo_pairs.py` | Runs every candidate, labels it correct / wrong / error, and builds (preferred, rejected) pairs. |
| `train_dpo.py` | Stage 2. DPO loss written by hand, with the merged SFT model as the frozen reference. |
| `self_correct_run.py` | Self-correction over a whole predictions file, batched for the GPU. |
| `model.py` | `QwenTextToSQL`, the `TextToSQLModel` class (`predict`, and `repair` for the self-correction loop). |
| `tests/` | pytest tests, no GPU and no downloads. |

Settings of the final model are in [`configs/qwen_spiderbird_sft_dpo.yaml`](../configs/qwen_spiderbird_sft_dpo.yaml). The training scripts take them as command line flags, and the commands are at the top of that file. Checkpoints go to `checkpoints/<name>/` and predictions to `outputs/approach1/<name>.jsonl` (both git-ignored). Set `TEXT2SQL_CKPT_DIR` and `TEXT2SQL_OUT_DIR` to put them on another disk.

## Method

1. **SFT.** LoRA (rank 32, alpha 64) on all attention and MLP projections, 3 epochs on Spider train + BIRD train, learning rate 2e-4.
2. **Candidates.** The SFT model is right on almost all of its own training questions, so sampling from it gives no wrong queries to learn from. We train two more SFT models, each without one half of the databases, and sample 8 queries per training question (temperature 1.0) from the model that did not see that question's database.
3. **Pairs.** Each candidate is executed. A question gives pairs only if it has at least one correct and one incorrect candidate. The preferred query is the correct one sampled most often, and up to 2 rejected ones are drawn from the rest. This gives 12,497 pairs.
4. **DPO.** A new LoRA adapter on top of the merged SFT model, beta 0.5, learning rate 1e-5, 1 epoch.
5. **Self-correction.** At inference a query that errors or times out is sent back with the error message, at most 2 times.

## Results

Execution accuracy (%) on dev, single run, seed 42. All rows are in `results/results.csv` with `approach = qwen`. The runs were done on Modal GPUs with the code in this folder (the paths were different there, the prompt text is byte-identical).

| Setting | Spider dev | BIRD dev |
|---------|-----------:|---------:|
| Qwen3-1.7B, no training | 59.5 | 26.5 |
| SFT | 72.4 | 44.2 |
| SFT + DPO | 74.4 | 48.4 |
| SFT + DPO + self-correction | 75.0 | 49.5 |

The two numbers quoted for approach 1 elsewhere are both from this table: 74.4 / 48.4 is without self-correction and 75.0 / 49.5 is with it.

What we saw with DPO:

- With learning rate 5e-5 and beta 0.05 or 0.1 the model breaks. It stops ending the query and Spider val drops from 74.7 to about 31. Beta 0.5 is stable.
- The pairs need both kinds of rejected queries. With only queries that fail to run, or only queries that run but return wrong rows, BIRD dev is below plain SFT (41.9 and 42.5 against 44.2, from a smaller run with 7,131 pairs).

## Commands

```bash
python -m pytest approach1_qwen                      # tests
python -m approach1_qwen.generate --data spider_dev --adapters sft_all,dpo_plain --out dpo_plain__spider_dev
python -m eval.evaluate --pred outputs/approach1/dpo_plain__spider_dev.jsonl --dataset spider --split dev --no_save
```

The full training sequence is in the config file. On an L40S (48 GB) SFT took 44 minutes with a peak of 38 GB of GPU memory, and DPO 25 minutes with 34.5 GB. On a 24 GB GPU lower `--max_tokens`.

## Checkpoints

`sft_all` and `dpo_plain` are LoRA adapters of about 134 MB each. They are not in git. Put both folders in `checkpoints/`.
