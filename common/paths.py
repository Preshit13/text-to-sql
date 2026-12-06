"""Where the data files are. Layout is the one in data/README.md.

By default everything is under <repo>/data. Set TEXT2SQL_DATA_DIR to keep the data somewhere else
(the BIRD train databases alone are about 30 GB).
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("TEXT2SQL_DATA_DIR", os.path.join(REPO_DIR, "data"))

SPIDER_DIR = os.path.join(DATA_DIR, "spider")
BIRD_DEV_DIR = os.path.join(DATA_DIR, "bird", "dev")
BIRD_TRAIN_DIR = os.path.join(DATA_DIR, "bird", "train")
AMBIQT_DIR = os.path.join(DATA_DIR, "ambiqt", "benchmark")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")          # the shared JSONL files
SPIDER_EVAL_DIR = os.path.join(DATA_DIR, "third_party", "test-suite-sql-eval")   # official Spider script
RESULTS_CSV = os.path.join(REPO_DIR, "results", "results.csv")


def db_path(dataset, db_id, split):
    """SQLite file of one database. val questions come from train, so they use the train databases."""
    if dataset == "spider":
        folder = "test_database" if split == "test" else "database"
        return os.path.join(SPIDER_DIR, folder, db_id, db_id + ".sqlite")
    if dataset == "bird":
        if split == "dev":
            return os.path.join(BIRD_DEV_DIR, "dev_databases", db_id, db_id + ".sqlite")
        return os.path.join(BIRD_TRAIN_DIR, "train_databases", db_id, db_id + ".sqlite")
    raise ValueError("unknown dataset " + dataset)


def tables_json(dataset, split):
    """tables.json (the schemas) for a dataset split."""
    if dataset == "spider":
        return os.path.join(SPIDER_DIR, "test_tables.json" if split == "test" else "tables.json")
    if split == "dev":
        return os.path.join(BIRD_DEV_DIR, "dev_tables.json")
    return os.path.join(BIRD_TRAIN_DIR, "train_tables.json")


def jsonl_path(dataset, split):
    """Shared-format file, e.g. jsonl_path("spider", "dev") -> data/processed/spider_dev.jsonl"""
    return os.path.join(PROCESSED_DIR, "%s_%s.jsonl" % (dataset, split))
