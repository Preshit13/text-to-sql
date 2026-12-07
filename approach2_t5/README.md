# approach2_t5/

Approach 2: full fine-tuning of an encoder-decoder model, **FLAN-T5-base** (`google/flan-t5-base`), for text-to-SQL. Owner: Preshit.

## Files

| File | What it does |
|------|--------------|
| `preprocess.py` | Builds input/target pairs from `data/processed/*.jsonl`. Input: `question \| evidence: ... \| db_id \| schema`. The evidence part only appears when there is evidence, and it comes before the schema so truncation only ever cuts schema text. Target: gold SQL with whitespace collapsed outside quotes. Its CLI prints token length stats. |
| `modeling.py` | `load_tokenizer_and_model(checkpoint)`. From a Hugging Face base checkpoint it adds `<` and `` ` `` as tokens, initialized as copies of `>` and `"` (input embeddings and the separate FLAN-T5 output projection). From one of our checkpoints it adds nothing. It also fixes T5's pre-tokenizer so added tokens keep their spaces. Always load tokenizers through it (see "Tokenizer notes" below). |
| `tokenizer_check.py` | Reports which characters in the gold SQL and schemas a tokenizer can't round-trip. `--fixed` checks the tokenizer as we train with it. |
| `train.py` | Fine-tunes all parameters with `Seq2SeqTrainer`. It generates SQL for the val split (greedy) at each evaluation and scores it with `eval.evaluate`, then keeps the checkpoint with the best **execution accuracy**. Supports `--resume` and `--smoke`. |
| `model.py` | `T5TextToSQL`, the `TextToSQLModel` implementation (`predict`, plus `predict_batch` for speed). |
| `predict.py` | Predicts a whole split, writes the predictions JSONL, and scores it with `eval.evaluate`. |
| `tests/` | pytest tests, with no network and no model downloads. |

Config: [`configs/t5_spider_base.yaml`](../configs/t5_spider_base.yaml). Outputs go under `outputs/<experiment_name>/` (git-ignored):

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

## Tokenizer notes

- T5's vocabulary has no `<` and no `` ` ``. We add both as tokens (`modeling.SQL_TOKENS`). `tokenizer_check --fixed` confirms only `í` and `ǵ` are still lost (one gold query each, accepted).
- With a plain `add_tokens`, T5's fast tokenizer loses the spaces around added tokens (`"a < b"` → `"a< b"`). `modeling.fix_pre_tokenizer` fixes that. transformers 5 rebuilds T5's pre-tokenizer on every load and ignores the saved `tokenizer.json`, so the fix has to run on every load. **Never load the tokenizer with `AutoTokenizer.from_pretrained` directly; use `modeling.load_tokenizer` / `load_tokenizer_and_model`.**
- Always decode with `clean_up_tokenization_spaces=False` (`modeling.DECODE_KWARGS`).
- transformers 5 forces `tie_word_embeddings=True` for T5, but it keeps FLAN-T5's separate `lm_head` when the checkpoint has both matrices. That is the "will NOT tie them" warning at load, and it is expected. `resize_token_embeddings` would re-tie them, so `modeling.py` resizes only when the new ids don't fit (never for FLAN-T5: 32128 rows, 32102 tokens), and raises an error if a resize ties them.
