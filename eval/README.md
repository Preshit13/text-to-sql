# eval/

The evaluation harness, shared by all approaches. Owner: Harsh. Every approach must be scored with it so the numbers can be compared.

- `sql_exec.py`: `execute_sql(db_path, sql, timeout=5.0)` runs a query on SQLite read-only and returns `(rows, None)` or `(None, error message)`. A query that runs too long comes back as a timeout error. `same_result(a, b)` compares two results as sets of rows (the BIRD rule).
- `evaluate.py`: `evaluate(predictions_file, dataset, split="dev", approach=..., setting=...)` prints the metrics and appends them to `results/results.csv`. `evaluate_model(model, dataset, ...)` does the same for any `TextToSQLModel`.
- `make_gold_predictions.py`: writes the gold SQL as a predictions file, to check the harness (should give 100).
- `tests/`: pytest tests, they need no dataset.

## Predictions file

JSONL, one line per question: `{"id": "spider_dev_0", "pred_sql": "SELECT ..."}`. The ids are the ones in `data/processed/`. A missing or empty prediction counts as wrong.

## Metrics

- `execution_accuracy`: the predicted query returns the same set of rows as the gold query. Same rule for Spider and BIRD.
- `execution_success_rate`: the predicted query runs without an error.
- `exact_match` and `spider_official_execution_accuracy` (Spider only): from the official test-suite script in `data/third_party/`. The official execution number is usually a bit higher than ours because it accepts a different column order.

## Usage

```
python -m eval.evaluate --pred outputs/my_preds.jsonl --dataset spider --approach t5 --setting base_selfcorrect_off
python -m eval.evaluate --pred outputs/my_preds.jsonl --dataset bird --split val --no_save     # just print
```

Dataset is `spider` or `bird`, split is `dev` (default), `val` or `test` (Spider only). In results.csv the dataset column is written as `spider_dev`, `bird_val` and so on.

## Sanity check

Phase 0 is finished when a predictions file that just copies the gold SQL scores 100% execution accuracy. Run this again whenever the harness changes:

```
python -m eval.make_gold_predictions spider dev /tmp/gold.jsonl
python -m eval.evaluate --pred /tmp/gold.jsonl --dataset spider --no_save
```
