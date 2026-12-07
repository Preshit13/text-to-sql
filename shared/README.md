# shared/

Pipeline components that any approach can add on top of its model:

| Component | What it does | Owner |
|-----------|--------------|-------|
| **Retrieval** | Finds relevant tables and similar few-shot examples for a question. | Preshit |
| **Self-correction loop** | Runs the generated SQL, catches errors or empty results, and asks the model to fix the query. | Harsh |
| **Ambiguity check** | Flags questions that are underspecified or map to more than one possible query. Evaluated on AmbiQT. | Kanad |

Optional: a **larger model reference** (owner: Kanad), a bigger off-the-shelf model run through the same interface, so we can show how far the three trained approaches are from it.

Each component should talk to models only through the `TextToSQLModel` interface in `common/`, so it works with all three approaches. When we report results, each component should be something we can switch on or off for ablations.

## Retrieval (`shared/retrieval.py`)

Two retrievers, both using a small sentence embedding model (default `sentence-transformers/all-MiniLM-L6-v2`, about 90 MB, cached under `HF_HOME`).

**Tables.** `TableRetriever` keeps only the tables a question probably needs, so the serialized schema is shorter. With the full schema, 23.5% of BIRD dev inputs and 2% of Spider train inputs are longer than T5's 512-token limit. Each table is embedded once per database as `table name: column one, column two` (underscores become spaces). The question, plus the evidence if there is any, is compared to each table by cosine similarity. Tables are then kept by one of these rules:

- `top_k`: the k highest-scoring tables.
- `token_budget` (with a `tokenizer`): tables in score order, as long as the serialized schema stays within the budget. The top table is always kept.
- Adaptive budget: `max_input_tokens` with a `tokenizer` and `build_input` (a function from schema text to the full model input). Tables are added in score order while the *full input*, special tokens included, stays within the limit. The top table is always kept, and if the full schema already fits, nothing is removed. This is what T5 uses (`retrieval.mode: adaptive` in its config).
- `expand_foreign_keys` (on by default): also adds tables that connect two selected tables through foreign keys, such as `singer_in_concert` between `singer` and `concert`. With a budget, a bridge table is added only if the schema still fits.

The result's `subset` is in schema order and goes straight into `serialize_schema`:

```python
from common import paths
from common.schema import serialize_schema
from approach2_t5.modeling import load_tokenizer
from shared.retrieval import SentenceTransformerEmbedder, TableRetriever

embedder = SentenceTransformerEmbedder()          # or SentenceTransformerEmbedder("other/model")
tables = TableRetriever(paths.tables_json("bird", "dev"), embedder)
tokenizer, _ = load_tokenizer("google/flan-t5-base")

selection = tables.retrieve(question, db_id, evidence=evidence,
                            token_budget=448, tokenizer=tokenizer)
schema_text = serialize_schema(tables.schemas[db_id], subset=selection.subset)
selection.scores    # similarity of every table, for inspection
```

If you serialize with options (types, keys, or sample values), pass the same options as `serialize_options={...}`, so the budget counts the tokens of the text you actually use. The fixed budget counts schema tokens only: the question, evidence, and db_id come on top of it. The adaptive budget counts the whole input:

```python
from approach2_t5.preprocess import format_input

selection = tables.retrieve(
    question, db_id, evidence=evidence, tokenizer=tokenizer, max_input_tokens=512,
    build_input=lambda schema_text: format_input(question, db_id, schema_text, evidence),
)
```

`score_tables_batch([(question, db_id, evidence), ...])` scores many questions with one embedder call, and `select(db_id, scores, ...)` applies any mode to precomputed scores.

**Few-shot examples.** `ExampleRetriever` embeds every question of a training split once. Then `similar(question, n)` returns the `n` most similar rows (`id`, `db_id`, `question`, `gold_sql`, `evidence`, `score`). Pass `query_id=` when the question itself is in the rows (it is never returned), `exclude_ids=` to skip specific rows, and `exclude_db_ids=[db_id]` to keep examples from other databases only:

```python
from common.io_utils import read_jsonl
from shared.retrieval import ExampleRetriever

examples = ExampleRetriever(read_jsonl(paths.jsonl_path("spider", "train")), embedder)
shots = examples.similar(question, 3, query_id=row_id)
```

Any object with `encode(list_of_texts) -> L2-normalized vectors` can replace the embedder. The tests use a word-overlap fake, so they need no download.

### Evaluating table retrieval

```bash
python -m shared.eval_retrieval --dataset spider --split dev
python -m shared.eval_retrieval --dataset bird --split dev
```

Gold tables come from the gold SQL (`approach3_linking.labels.extract_links`). The script reports, for the full schema, `top_k` 1 to 5, schema token budgets of 384, 448, and 512, and the adaptive 512 budget (flan-t5-base tokenizer):

| Column | Meaning |
|--------|---------|
| strict R | % of questions where every gold table is kept |
| table R | % of gold tables kept |
| tables kept/full | average tables kept vs. in the full schema |
| > 512 % | % of full T5 inputs (`format_input`, keys off) still over 512 tokens |
| p95 tok | 95th percentile of the full T5 input length |

Options: `--model` (embedding model), `--no-fk` (turn off bridge tables), `--limit N`, and `--split train` or `val`.

Results with all-MiniLM-L6-v2 and bridge tables on:

| Setting | Spider train: strict R / > 512 | BIRD dev: strict R / > 512 |
|---------|-------------------------------:|---------------------------:|
| full schema | 100.0 / 2.0% | 100.0 / 23.5% |
| top_k=3 | 87.5 / 0.1% | 86.6 / 16.2% |
| budget=384 | 99.7 / 0.0% | 87.5 / 1.3% |
| budget=448 | 99.7 / 0.0% | 91.3 / 2.2% |
| budget=512 | 99.8 / 1.4% | 95.7 / 13.4% |
| adaptive 512 | (Spider dev: 100.0 / 0.0%) | 92.7 / 1.2% |

The recommended setting for T5 is the adaptive 512 budget. On BIRD dev it beats every fixed budget (92.7% strict recall vs. 91.3% for `budget=448`, and 1.2% of inputs over the limit vs. 2.2%). The remaining 1.2% are questions whose single best table is already too long. On Spider it removes tables only from the few inputs that are too long.
