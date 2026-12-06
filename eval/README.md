# eval/

The evaluation harness, shared by all approaches.

Planned contents:
- Loaders for the Spider and BIRD dev sets
- Metrics: execution accuracy, exact match for Spider, and the official BIRD metrics where we use them
- A runner that takes any `TextToSQLModel`, scores it, and appends a row to `results/results.csv`
- Tests (pytest) for the metric code

Every approach must be scored with this harness so the numbers can be compared.
