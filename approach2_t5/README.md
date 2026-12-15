# approach2_t5/

Approach 2: full fine-tuning of an encoder-decoder model, **FLAN-T5-base** (`google/flan-t5-base`), for text-to-SQL. Owner: Preshit.

## Files

| File | What it does |
|------|--------------|
| `preprocess.py` | Builds input/target pairs from `data/processed/*.jsonl`. Input: `question \| evidence: ... \| db_id \| schema`. The evidence part only appears when there is evidence, and it comes before the schema so truncation only ever cuts schema text. Target: gold SQL with whitespace collapsed outside quotes. With the config's `retrieval:` section enabled, the schema holds only the tables retrieval selects (`RetrievalInputs`, see below). Its CLI prints token length stats. |
| `modeling.py` | `load_tokenizer_and_model(checkpoint)`. From a Hugging Face base checkpoint it adds `<` and `` ` `` as tokens, initialized as copies of `>` and `"` (input embeddings and the separate FLAN-T5 output projection). From one of our checkpoints it adds nothing. It also fixes T5's pre-tokenizer so added tokens keep their spaces. Always load tokenizers through it (see "Tokenizer notes" below). |
| `tokenizer_check.py` | Reports which characters in the gold SQL and schemas a tokenizer can't round-trip. `--fixed` checks the tokenizer as we train with it. |
| `train.py` | Fine-tunes all parameters with `Seq2SeqTrainer`. It generates SQL for the val split (greedy) at each evaluation and scores it with `eval.evaluate`, then keeps the checkpoint with the best **execution accuracy**. Supports `--resume` and `--smoke`. |
| `model.py` | `T5TextToSQL`, the `TextToSQLModel` implementation (`predict`, plus `predict_batch` for speed). |
| `predict.py` | Predicts a whole split, writes the predictions JSONL, and scores it with `eval.evaluate`. |
| `self_correction.py` | Execution-guided selection for T5: the first beam candidate that runs (fallback), then error-guided, schema-grounded repair of the candidates when none runs. Why not `shared/self_correction.py`: see "Fallback and self-correction" below. |
| `eval_inference.py` | Predicts a split once with 4 beam candidates and writes one predictions file per setting (`spiderbird_retrieval_fallback`, `spiderbird_retrieval_selfcorrect_on`, and the no-fallback baseline). |
| `error_analysis.py` | Error report for a predictions file: outcomes, error types, EX by joins and difficulty, unquoted names; `--baseline` compares two runs. |
| `tests/` | pytest tests, with no network and no model downloads. |

Configs:

- [`configs/t5_spider_base.yaml`](../configs/t5_spider_base.yaml): Spider only, full schema (no retrieval).
- [`configs/t5_spiderbird_retrieval.yaml`](../configs/t5_spiderbird_retrieval.yaml): Spider + BIRD train combined, table retrieval in adaptive mode, model selection on the average of spider val and bird val. See "Table retrieval and Spider + BIRD training" below.

Outputs go under `outputs/<experiment_name>/` (git-ignored):

```
outputs/t5_spider_base/
├── config.yaml                     the config the run used
├── checkpoints/checkpoint-<step>/  Trainer checkpoints with tokenizer (save_total_limit + the best one)
├── val_predictions/step-<step>.jsonl
├── val_history.jsonl               val execution accuracy at every evaluation
├── best/                           the selected model + tokenizer + selection.json
└── predictions/spider_dev.jsonl    written by predict.py
```

## Local commands (from the repo root, venv active)

```bash
python -m pytest approach2_t5                                   # tests
python -m approach2_t5.preprocess --config configs/t5_spider_base.yaml --split train   # length stats
python -m approach2_t5.tokenizer_check --fixed                  # should print OK: only í and ǵ lost
python -m approach2_t5.train --config configs/t5_spider_base.yaml --smoke              # ~3 min on CPU
python -m approach2_t5.predict --config configs/t5_spider_base.yaml \
    --checkpoint outputs/t5_spider_base_smoke/best --dataset spider --split val --no_save \
    --out outputs/t5_spider_base_smoke/predictions/spider_val.jsonl
```

`--smoke` switches to `google/flan-t5-small`, 64 train and 32 val examples, and 8 steps, and writes to `outputs/t5_spider_base_smoke/`. It only checks that the pipeline runs; the score will be about 0. Delete that folder before running it again, or add `--resume`.

Set `HF_HOME` before downloading anything (e.g. `E:\hf-cache` on Windows), so model weights don't fill the system disk.

## Table retrieval and Spider + BIRD training

With the full schema, 23.5% of BIRD dev inputs are longer than T5's 512-token limit, and truncation then cuts schema text. Table retrieval (`shared/retrieval.py`) keeps only the tables the question most likely needs. Turn it on with an optional `retrieval:` section in the config:

```yaml
retrieval:
  enabled: true
  embedding_model: sentence-transformers/all-MiniLM-L6-v2   # ~90 MB, downloaded once into HF_HOME
  mode: adaptive            # or fixed
  schema_budget: null       # fixed mode only: schema token budget, e.g. 448
  expand_foreign_keys: true # also add join bridge tables, if they fit
```

- **adaptive** (recommended): tables are added in order of similarity to the question (plus evidence) while the *full* input (question, evidence, db_id, schema, EOS) fits in `training.max_input_length`. The top table is always kept. If the full schema already fits, nothing is removed, so short Spider inputs are unchanged.
- **fixed**: tables are added while the *schema text alone* fits in `schema_budget` tokens.

The same class, `preprocess.RetrievalInputs`, builds the inputs in training (`build_examples`) and in inference (`T5TextToSQL.predict` / `predict_batch`), so both see the same format. Each database's tables are embedded once. Without the section (or with `enabled: false`), inputs are built exactly as before.

On BIRD dev (from `python -m shared.eval_retrieval --dataset bird --split dev`), adaptive mode keeps every gold table for 92.7% of questions and brings inputs over 512 tokens from 23.5% to 1.2%. The remaining 1.2% are questions whose single best table is already too long. On Spider dev nothing is over the limit, so nothing changes.

**Several datasets.** A config can train on several datasets and choose the validation sets used for model selection:

```yaml
dataset: bird                    # default --dataset for predict.py and preprocess.py
train_datasets: [spider, bird]   # train splits combined, shuffled with the seed
val_datasets: [spider, bird]     # each scored and logged; selection uses the average
```

Both lists default to `[dataset]`, so single-dataset configs behave as before. With several val sets, each evaluation writes `val_predictions/<dataset>_step-<step>.jsonl`, and `val_history.jsonl` holds `spider_execution_accuracy`, `bird_execution_accuracy`, and their unweighted average `execution_accuracy`, which selects the best checkpoint. `max_val_examples` applies per val set.

`configs/t5_spiderbird_retrieval.yaml` uses all of this. It keeps `max_target_length: 256`, because only 0.5% of BIRD dev gold SQL is longer, and runs 12 epochs: 17,378 train examples, about 6,520 steps, roughly 9 hours on a Kaggle T4 including validation. The step and time estimate is in the config's comments. If the first logged steps take more than about 4.5 s each, set `num_epochs: 10` before the run gets far.

```bash
python -m approach2_t5.preprocess --config configs/t5_spiderbird_retrieval.yaml --split dev --dataset bird   # length stats with retrieval
python -m approach2_t5.train --config configs/t5_spiderbird_retrieval.yaml --resume
python -m approach2_t5.predict --config configs/t5_spiderbird_retrieval.yaml \
    --checkpoint outputs/t5_spiderbird_retrieval/best --dataset bird --split dev
python -m approach2_t5.predict --config configs/t5_spiderbird_retrieval.yaml \
    --checkpoint outputs/t5_spiderbird_retrieval/best --dataset spider --split dev
```

### BIRD data for this config

Locally, download BIRD train as described in [data/README.md](../data/README.md) and rebuild the shared files with `python -m common.build_jsonl`. That writes `data/processed/bird_train.jsonl` and `bird_val.jsonl`. `bird_val` is 4 whole BIRD *train* databases held out of training (409 questions), so it runs on `data/bird/train/train_databases/`.

What the run needs, on top of the Spider files:

| File | Used for |
|------|----------|
| `data/processed/bird_train.jsonl`, `bird_val.jsonl`, `bird_dev.jsonl` | questions (all of `data/processed/` is packaged anyway) |
| `data/bird/train/train_tables.json` | schemas for bird train and bird val |
| `data/bird/train/train_databases/<db>/` for the **val databases only** | executing SQL to score bird val during training |
| `data/bird/dev/dev_tables.json`, `data/bird/dev/dev_databases/` | prediction and scoring on bird dev |

Training itself never opens a train database (`sample_values: 0`), so the roughly 30 GB of BIRD train databases are not needed, only the val ones. Package everything into one zip, which replaces `text2sql_spider_data.zip` (from the repo root, Git Bash):

```bash
python -c "import json; print('\n'.join(sorted({'data/bird/train/train_databases/' + json.loads(l)['db_id'] for l in open('data/processed/bird_val.jsonl', encoding='utf-8')})))" > bird_val_dbs.txt
zip -r text2sql_spider_bird_data.zip \
    data/spider/tables.json data/spider/database data/processed data/third_party \
    data/bird/train/train_tables.json $(cat bird_val_dbs.txt) \
    data/bird/dev/dev_tables.json data/bird/dev/dev_databases
rm bird_val_dbs.txt
```

Upload it as the Kaggle dataset instead of the Spider-only zip. The Kaggle cell that finds `data/spider/tables.json` and copies `data/` to `/tmp/data` works unchanged, and it brings the BIRD folders along. Then clone the branch that has this config and train with `configs/t5_spiderbird_retrieval.yaml`. Keep *Internet* on: the first run downloads flan-t5-base and all-MiniLM-L6-v2 into `HF_HOME`.

## Training on a cloud GPU

General rules for both platforms:

- **Always pass `--resume`.** It continues from the latest checkpoint in `outputs/<experiment>/checkpoints/` and starts fresh if there is none. Without it, `train.py` refuses to write into a folder that already has checkpoints.
- **Precision** is chosen automatically: bf16 on A100/L4/H100, fp32 on T4/P100/V100. fp16 is never used.
- **Disk:** a flan-t5-base checkpoint with optimizer state is about 3 GB. With `save_total_limit: 2`, plus the best checkpoint and `best/`, expect up to about 10 GB.
- Spider needs only `data/spider/tables.json`, `data/spider/database/`, `data/processed/`, and `data/third_party/test-suite-sql-eval/` (the official script, used for exact match). About 1.3 GB. Package them once on your own machine:

  ```bash
  # from the repo root (Git Bash / macOS / Linux)
  zip -r text2sql_spider_data.zip data/spider/tables.json data/spider/database data/processed data/third_party
  ```

### Google Colab

1. *Runtime → Change runtime type → GPU.* An A100 or L4 gets bf16; a T4 runs in fp32 and works, just more slowly.
2. Upload `text2sql_spider_data.zip` to your Google Drive once (e.g. `MyDrive/text2sql/`).
3. In the notebook:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")

   import os
   os.environ["HF_HOME"] = "/content/hf-cache"          # local disk; weights re-download fast
   os.environ["TEXT2SQL_DATA_DIR"] = "/content/data"     # SQLite on local disk, not on Drive (much faster)
   ```

   ```bash
   !git clone -b t5-baseline https://github.com/Preshit13/text-to-sql.git /content/text-to-sql
   %cd /content/text-to-sql
   !python --version                                    # expect 3.12.x
   # Keep Colab's CUDA build of torch: install everything except the torch pin.
   !grep -v '^torch==' requirements.txt > /tmp/req-notorch.txt && pip install -q -r /tmp/req-notorch.txt
   !python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
   !python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

   # Data: unzip into /content (the zip contains a data/ folder).
   !unzip -q /content/drive/MyDrive/text2sql/text2sql_spider_data.zip -d /content

   # Checkpoints straight to Drive, so they survive disconnects.
   !mkdir -p /content/drive/MyDrive/text2sql/outputs && ln -sfn /content/drive/MyDrive/text2sql/outputs outputs

   !python -m pytest -q
   !python -m approach2_t5.train --config configs/t5_spider_base.yaml --resume
   ```

4. After a disconnect, run the same cells again. `--resume` picks up from the last checkpoint on Drive. The data unzip and pip install have to be repeated each session, because only Drive persists.

### Kaggle

1. Upload `text2sql_spider_data.zip` as a private Kaggle Dataset (*Datasets → New dataset*), e.g. named `text2sql-spider`. Kaggle unzips it under `/kaggle/input/datasets/<username>/<dataset>/` (the exact depth can vary, so the notebook below searches for it).
2. New notebook. In *Settings*, turn on *Accelerator: GPU* (T4 ×2 or P100, both fp32) and *Internet*. Then *Add input* → your dataset.
3. In the notebook:

   ```python
   import os
   os.environ["HF_HOME"] = "/tmp/hf-cache"
   os.environ["TEXT2SQL_DATA_DIR"] = "/tmp/data"
   os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # one GPU; DataParallel on T4 x2 is not worth it here
   ```

   ```bash
   !git clone -b t5-baseline https://github.com/Preshit13/text-to-sql.git /kaggle/working/text-to-sql
   %cd /kaggle/working/text-to-sql
   !grep -v '^torch==' requirements.txt > /tmp/req-notorch.txt && pip install -q -r /tmp/req-notorch.txt
   !python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
   ```

   ```python
   # /kaggle/input is read-only, and datasets are mounted under
   # /kaggle/input/datasets/<username>/<dataset>/. Find the data folder and copy it to local disk.
   import glob, os, shutil
   hits = glob.glob("/kaggle/input/**/data/spider/tables.json", recursive=True)
   assert len(hits) == 1, f"expected one data/spider/tables.json under /kaggle/input, found {hits}"
   data_dir = os.path.dirname(os.path.dirname(hits[0]))   # .../data
   shutil.copytree(data_dir, "/tmp/data", dirs_exist_ok=True)
   print("copied", data_dir, "-> /tmp/data")
   assert os.path.isfile("/tmp/data/spider/tables.json")
   ```

   ```bash
   !python -m pytest -q
   !python -m approach2_t5.train --config configs/t5_spider_base.yaml --resume
   ```

4. **Keeping checkpoints:** only `/kaggle/working` (20 GB) is saved, and only when you *Save Version* (Save & Run All runs the notebook start to end within the 12-hour limit, then keeps `/kaggle/working`). `outputs/` is inside the clone in `/kaggle/working`, so a saved version keeps it. To continue in a later session, add the previous version's output as an input, then copy its `outputs/` back before training with `--resume`:

   ```bash
   !cp -r /kaggle/input/<previous-version-output>/text-to-sql/outputs /kaggle/working/text-to-sql/
   ```

## Predicting on dev and recording results

Once training has finished (`outputs/t5_spider_base/best/` exists):

```bash
python -m approach2_t5.predict --config configs/t5_spider_base.yaml \
    --checkpoint outputs/t5_spider_base/best --dataset spider --split dev
```

This writes `outputs/t5_spider_base/predictions/spider_dev.jsonl`, scores it with `eval.evaluate` (approach `t5`, setting `inference.setting` from the config, i.e. `base_selfcorrect_off`), and appends one row per metric to `results/results.csv`, with the checkpoint path in `notes`. Add `--no_save` to only print the scores. Decoding uses beam search with `inference.num_beams`.

On a cloud machine `results/results.csv` changes in that clone only. Copy the new rows into your local checkout (or commit them from there) and open a PR as usual. Use val for tuning; run dev only for numbers you report.

## Fallback and self-correction (Run B)

`eval_inference.py` runs one beam search with 4 candidates per question and picks the SQL in one of these ways:

| Setting | What is returned |
|---------|------------------|
| `spiderbird_retrieval_selfcorrect_off` | the first beam candidate, as `predict.py` (the existing results.csv rows) |
| `spiderbird_retrieval_fallback` | the first candidate that runs; empty candidates are skipped; if none runs, the first |
| `spiderbird_retrieval_selfcorrect_on` | the fallback; if no candidate runs, each candidate is repaired using its SQLite error and the schema (near-miss column or table name, alias of the table that has the column, backticks around names like `Free Meal Count (K-12)`), up to 3 errors in a row, and the first repaired query that runs is returned |

`shared/self_correction.py` is not used because:
- Its "reprompt" strategy needs a chat-style `model.repair(...)`, which T5 doesn't have, so for T5 it silently falls back to "fallback".
- Its fallback counts an empty candidate as a query that runs (SQLite runs `""` without an error).
- It decodes twice per question, with different beam widths.

Appending the error to T5's input and decoding again was not tried: the model never saw such inputs in training, and each attempt costs another beam search. Repairs only make a query run, so their effect on EX has to be measured. Applied to the saved top-1 predictions alone, they raise EX from 55.61 to 57.64 (Spider dev) and from 15.91 to 18.32 (BIRD dev).

`--limit N` writes `..._limitN.jsonl`, for quick local checks (`--device cpu`).

### On Kaggle

Use the notebook setup from "Kaggle" above (GPU on, the Spider + BIRD dataset added, data copied to `/tmp/data`), cloning a branch that has `eval_inference.py`. Add the Run B training notebook's saved output as an input, then:

```bash
!cp -r /kaggle/input/<run-b-version-output>/text-to-sql/outputs /kaggle/working/text-to-sql/
!ls outputs/t5_spiderbird_retrieval/best
!python -m pytest -q
```

```bash
!python -m approach2_t5.eval_inference --config configs/t5_spiderbird_retrieval.yaml \
    --checkpoint outputs/t5_spiderbird_retrieval/best --dataset spider --split dev --setting all --device cuda
!python -m approach2_t5.eval_inference --config configs/t5_spiderbird_retrieval.yaml \
    --checkpoint outputs/t5_spiderbird_retrieval/best --dataset bird --split dev --setting all --device cuda
```

`--setting all` writes the files of all three settings from one beam search (the baseline file should reproduce 55.61 / 15.91; it is not scored again below). To run one setting, pass its name instead. Then add the rows to `results/results.csv`:

```bash
!python -m eval.evaluate --pred outputs/t5_spiderbird_retrieval/predictions/spider_dev_spiderbird_retrieval_fallback.jsonl \
    --dataset spider --split dev --approach t5 --setting spiderbird_retrieval_fallback \
    --notes "flan-t5-base, Spider+BIRD, adaptive retrieval, 4 beams, first that runs"
!python -m eval.evaluate --pred outputs/t5_spiderbird_retrieval/predictions/spider_dev_spiderbird_retrieval_selfcorrect_on.jsonl \
    --dataset spider --split dev --approach t5 --setting spiderbird_retrieval_selfcorrect_on \
    --notes "flan-t5-base, Spider+BIRD, adaptive retrieval, 4 beams, fallback + error-guided repair"
!python -m eval.evaluate --pred outputs/t5_spiderbird_retrieval/predictions/bird_dev_spiderbird_retrieval_fallback.jsonl \
    --dataset bird --split dev --approach t5 --setting spiderbird_retrieval_fallback \
    --notes "flan-t5-base, Spider+BIRD, adaptive retrieval, 4 beams, first that runs"
!python -m eval.evaluate --pred outputs/t5_spiderbird_retrieval/predictions/bird_dev_spiderbird_retrieval_selfcorrect_on.jsonl \
    --dataset bird --split dev --approach t5 --setting spiderbird_retrieval_selfcorrect_on \
    --notes "flan-t5-base, Spider+BIRD, adaptive retrieval, 4 beams, fallback + error-guided repair"
!tail -n 12 results/results.csv
```

As with `predict.py`, the rows change `results/results.csv` in the Kaggle clone only: copy them into your local checkout.

## Tokenizer notes

- T5's vocabulary has no `<` and no `` ` ``. We add both as tokens (`modeling.SQL_TOKENS`). `tokenizer_check --fixed` confirms only `í` and `ǵ` are still lost (one gold query each, accepted).
- With a plain `add_tokens`, T5's fast tokenizer loses the spaces around added tokens (`"a < b"` → `"a< b"`). `modeling.fix_pre_tokenizer` fixes that. transformers 5 rebuilds T5's pre-tokenizer on every load and ignores the saved `tokenizer.json`, so the fix has to run on every load. **Never load the tokenizer with `AutoTokenizer.from_pretrained` directly; use `modeling.load_tokenizer` / `load_tokenizer_and_model`.**
- Always decode with `clean_up_tokenization_spaces=False` (`modeling.DECODE_KWARGS`).
- transformers 5 forces `tie_word_embeddings=True` for T5, but it keeps FLAN-T5's separate `lm_head` when the checkpoint has both matrices. That is the "will NOT tie them" warning at load, and it is expected. `resize_token_embeddings` would re-tie them, so `modeling.py` resizes only when the new ids don't fit (never for FLAN-T5: 32128 rows, 32102 tokens), and raises an error if a resize ties them.
