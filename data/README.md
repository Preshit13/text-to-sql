# data/

Holds the raw datasets, their SQLite databases, and the converted files in the shared format. Everything in this folder except this README is git-ignored. Each team member downloads the data locally.

We use three datasets:

| Dataset | What we use it for |
|---------|--------------------|
| Spider  | Training and evaluation (dev set) |
| BIRD    | Training and evaluation (dev set); each question comes with an evidence hint |
| AmbiQT  | Evaluating the ambiguity check; ambiguous questions built from Spider, each with two valid SQL queries |

## Expected layout

```
data/
├── README.md
├── spider/
│   ├── train_spider.json
│   ├── train_others.json
│   ├── dev.json
│   ├── tables.json
│   └── database/
│       └── <db_id>/<db_id>.sqlite
├── bird/
│   ├── train/
│   │   ├── train.json
│   │   ├── train_tables.json
│   │   └── train_databases/<db_id>/<db_id>.sqlite
│   └── dev/
│       ├── dev.json
│       ├── dev_tables.json
│       └── dev_databases/<db_id>/<db_id>.sqlite
├── ambiqt/
│   └── ...                  # TODO: fill in once downloaded
└── processed/               # converted files in the shared format
    └── <dataset>_<split>.jsonl
```

The file names above come from the official releases. Fix this tree if the downloaded archives turn out to be different.

`processed/` is written by the conversion script in `common/`. See [common/README.md](../common/README.md#shared-data-format) for the record format.

## Spider

- **Source:** TODO: add the official download link.
- **Version:** TODO: record the release we use.
- **Steps:**
  1. TODO: download the archive.
  2. Extract it into `data/spider/`.
  3. TODO: write down any renaming or cleanup steps.

## BIRD

- **Source:** TODO: add the official download link.
- **Version:** TODO: record the release we use.
- **Steps:**
  1. TODO: download the train and dev archives.
  2. Extract them into `data/bird/train/` and `data/bird/dev/`.
  3. TODO: write down any renaming or cleanup steps.

## AmbiQT

- **Paper:** "Benchmarking and Improving Text-to-SQL Generation under Ambiguity" (Bhaskar et al., EMNLP 2023).
- **Source:** TODO: add the official download link.
- **Version:** TODO: record the release we use.
- **Steps:**
  1. TODO: download the release.
  2. Extract it into `data/ambiqt/`.
  3. TODO: write down whether it uses Spider's databases as they are, or ships its own modified schemas and databases.

## Notes

- Do not commit datasets or `.sqlite` files.
- Code should take data paths from config files in `configs/`, not hard-code them.
