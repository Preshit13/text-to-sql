# eval/

The evaluation harness, shared by all approaches. Owner: Harsh.

Planned contents:
- Loaders for the Spider, BIRD, and AmbiQT dev sets, in the shared format (see [common/README.md](../common/README.md#shared-data-format))
- `execute_sql(db_path, sql)`: runs a query with a timeout and returns either the result rows or an error
- `evaluate(predictions_file, dataset)`: scores a file of predictions and appends rows to `results/results.csv`
- A runner that takes any `TextToSQLModel`, writes its predictions file, and calls `evaluate`
- Tests (pytest) for the metric code

## Metrics

| metric                   | meaning                                                                  | datasets      |
|--------------------------|--------------------------------------------------------------------------|---------------|
| `execution_accuracy`     | the predicted query returns the same result as the gold query            | all           |
| `exact_match`            | the predicted query matches the gold query, using Spider's official script | Spider        |
| `execution_success_rate` | the predicted query runs without an error or timeout, right or wrong     | all           |

We also report the official BIRD metrics where we use them.

TODO: define the predictions file format (for example, JSONL with `id` and `predicted_sql`).

## Sanity check

Phase 0 is finished when a predictions file that just copies the gold SQL scores 100% execution accuracy on every dataset. Run this check again whenever the harness changes.

Every approach must be scored with this harness so the numbers can be compared.
