# common/

Interfaces and utilities that every approach depends on.

- `interface.py`: the abstract `TextToSQLModel` class. Every approach implements `predict(question, db_id, evidence=None, num_candidates=1) -> list[str]`, so the eval harness, the shared components, and the demo can call any approach the same way.
- `schema.py`: loads Spider/BIRD `tables.json` files and turns a schema into model input text. Options cover column types, primary and foreign keys, sample values, and serializing only a subset of tables and columns. Run `python -m common.schema` from the repo root to see examples.

Put code here only if all three approaches use it. Keep it small and stable. Changes to the interface affect everyone, so discuss them with the team before merging.

## Shared data format

Spider, BIRD, and AmbiQT are converted into one JSONL format, so every approach and the eval harness read the same records. Each line of a file in `data/processed/` is one example:

| field      | type            | meaning                                                              |
|------------|-----------------|----------------------------------------------------------------------|
| `id`       | string          | unique across all datasets and splits                                |
| `dataset`  | string          | `spider`, `bird`, or `ambiqt`                                        |
| `db_id`    | string          | the database id; use it with `schema.database_path` to find the file |
| `question` | string          | the natural-language question                                        |
| `evidence` | string or null  | BIRD's external knowledge hint; `null` for Spider and AmbiQT         |
| `gold_sql` | string          | the reference SQL query                                              |
| `split`    | string          | `train`, `validation`, or `dev`                                      |

Splits:

- `train`: the official training set, minus the validation slice.
- `validation`: a small slice held out from `train` (seed 42) for model selection and early stopping.
- `dev`: the official dev set. This is our test set: final numbers in `results/results.csv` come from it, so do not tune on it.

Example record:

```json
{"id": "spider_dev_0000", "dataset": "spider", "db_id": "concert_singer", "question": "How many singers do we have?", "evidence": null, "gold_sql": "SELECT count(*) FROM singer", "split": "dev"}
```

Open questions for the conversion script (owner: Harsh):

- TODO: the exact `id` scheme and the size of the validation slice.
- TODO: AmbiQT has two valid SQL queries per question, but `gold_sql` holds one. Decide how to store the second (for example, an extra `alt_sql` field used only by AmbiQT).
