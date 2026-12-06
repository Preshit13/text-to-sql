# data/

Holds the raw datasets and SQLite databases. Everything in this folder except this README is git-ignored. Each team member downloads the data locally.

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
└── bird/
    ├── train/
    │   ├── train.json
    │   ├── train_tables.json
    │   └── train_databases/<db_id>/<db_id>.sqlite
    └── dev/
        ├── dev.json
        ├── dev_tables.json
        └── dev_databases/<db_id>/<db_id>.sqlite
```

The file names above come from the official releases. Fix this tree if the downloaded archives turn out to be different.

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

## Notes

- Do not commit datasets or `.sqlite` files.
- Code should take data paths from config files in `configs/`, not hard-code them.
