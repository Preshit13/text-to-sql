# approach3_linking/

Approach 3: a **BERT-style schema linking classifier** combined with a **separate small SQL generator**.

Owner: Kanad

## Idea

Real databases have many tables and columns, and most of them are irrelevant to any one question. Instead of giving a small model the whole schema, a classifier first picks the tables and columns the question needs. The generator then writes SQL from the question plus that pruned schema, which is shorter and less distracting.

```
question + full schema
        │
        ▼
schema linking classifier ──► relevance score for every table and column
        │
        ▼
pruning ──► keep the high-scoring tables and columns
        │
        ▼
small SQL generator (question + pruned schema [+ BIRD evidence]) ──► SQL candidates
```

## Planned steps

1. **Linking labels.** For each training example, find which tables and columns the gold SQL uses (parsed with `sqlglot`). These are the classifier's positive labels; every other table and column is a negative.
2. **Classifier.** A BERT-style encoder that reads the question together with one table or column (for example `question [SEP] table.column (type)`) and predicts whether it is used. Trained on `train`, with the threshold tuned on `validation`.
3. **Pruning.** Keep tables and columns above the threshold, always keep the primary and foreign keys needed to join them, and serialize the result with `common.schema.serialize_schema(schema, subset=...)`. Missing a needed column breaks the query, so the threshold should favor recall over precision.
4. **Generator.** A small sequence-to-sequence model that takes the question, the pruned schema, and BIRD evidence, and returns `num_candidates` SQL strings with beam search.
5. **Interface.** A `TextToSQLModel` subclass (see `common/interface.py`) that runs both stages inside `predict`.

TODO: confirm the encoder, generator model, and training settings against the project plan.

## Evaluation

- Linking quality on `dev`: recall and precision of the predicted tables and columns against the gold ones.
- End-to-end: execution accuracy (and exact match on Spider) through the shared `eval/` harness, rows added to `results/results.csv` with `approach = linking`.
- Ablation: the same generator with the full schema instead of the pruned one, to show what linking adds.

## Planned files

| File | Purpose |
|------|---------|
| `labels.py` | Extract gold tables and columns from SQL for training labels |
| `classifier.py` | Linking classifier: dataset, training, and scoring |
| `prune.py` | Turn classifier scores into a schema subset |
| `generator.py` | Generator training and decoding |
| `model.py` | `TextToSQLModel` subclass that runs both stages |
| `tests/` | pytest tests |

Configs go in `configs/` as `linking_<dataset>_<description>.yaml`.
