# data/

Holds the raw datasets, their SQLite databases, and the converted files in the shared format. Everything in this folder except this README is git-ignored. Each team member downloads the data locally.

We use three datasets:

| Dataset | What we use it for |
|---------|--------------------|
| Spider  | Training and evaluation (dev set) |
| BIRD    | Training and evaluation (dev set); each question comes with an evidence hint |
| AmbiQT  | Evaluating the ambiguity check; ambiguous questions built from Spider, each with two valid SQL queries |

## Quick setup

From the repo root (needs about 50 GB free, and `pip install -r requirements.txt` first):

```
sh common/download_data.sh        # Spider, BIRD dev + train, AmbiQT, official Spider eval script
python -m common.build_jsonl      # writes the shared-format files to data/processed/
```

If you want the data on another disk, set `TEXT2SQL_DATA_DIR=/some/path` before both commands (and whenever you run code). All code gets its paths from `common/paths.py`.

Check that it worked. Gold SQL as predictions should score 100:

```
python -m eval.make_gold_predictions spider dev /tmp/gold.jsonl
python -m eval.evaluate --pred /tmp/gold.jsonl --dataset spider --no_save
```

## Layout after the download

```
data/
├── README.md
├── spider/                      (the spider_data folder from the official zip)
│   ├── train_spider.json, train_others.json, dev.json, test.json
│   ├── tables.json, test_tables.json
│   ├── database/<db_id>/<db_id>.sqlite          (train and dev databases)
│   └── test_database/<db_id>/<db_id>.sqlite
├── bird/
│   ├── train/   train.json, train_tables.json, train_databases/<db_id>/<db_id>.sqlite
│   └── dev/     dev.json, dev_tables.json, dev_databases/<db_id>/<db_id>.sqlite
├── ambiqt/                      (clone of the AmbiQT repo, data is in benchmark/)
├── third_party/test-suite-sql-eval/   (official Spider evaluation script)
├── processed/                   (shared format, made by common/build_jsonl.py)
└── raw/                         (the downloaded zips, can be deleted)
```

## Sources

- **Spider:** https://yale-lily.github.io/spider (Google Drive file id `1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`, the release that includes the test set).
- **BIRD:** https://bird-bench.github.io . dev: `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip` (the 2024-06-27 version, it unzips as `dev_20240627` and the script renames it to `dev`). train: `https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip` (9 GB zipped, slow server, the script downloads it in parallel pieces).
- **AmbiQT:** https://github.com/testzer0/AmbiQT
- **Official Spider eval:** https://github.com/taoyds/test-suite-sql-eval

## Shared format (data/processed/*.jsonl)

One JSON object per line with the fields `id`, `dataset`, `db_id`, `question`, `evidence` (BIRD only, else null), `gold_sql`, `split`.

| File | Questions | Notes |
|---|---|---|
| spider_train.jsonl | 8,359 | train_spider + train_others, minus the val databases |
| spider_val.jsonl | 300 | 7 whole databases held out of train (seed 42) |
| spider_dev.jsonl | 1,034 | |
| spider_test.jsonl | 2,147 | |
| bird_train.jsonl | 9,019 | |
| bird_val.jsonl | 409 | 4 whole databases held out of train |
| bird_dev.jsonl | 1,534 | also has `difficulty` |
| ambiqt_validation.jsonl | 3,046 | extra fields: `gold_sqls` (both readings), `ambiguity_type`, `schema` (AmbiQT's changed schema as text) |

Val is made of whole databases so that val questions are on schemas not seen in training, like dev. Use val for tuning and keep dev for final numbers. Val questions use the train databases.

Load them with:

```python
from common import paths
from common.io_utils import read_jsonl
rows = read_jsonl(paths.jsonl_path("spider", "dev"))
db_file = paths.db_path("spider", rows[0]["db_id"], "dev")
```

## Notes

- Do not commit datasets or `.sqlite` files.
