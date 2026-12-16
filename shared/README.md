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

## Ambiguity check (`shared/ambiguity.py`)

Flags a question that fits more than one reading of the schema and writes a clarifying question to ask the user, such as `Did you mean "artist" or "performer"?`, instead of guessing. Two detectors, and `combine()` which joins them, return the same `AmbiguityResult` (`ambiguous`, `score`, `alternatives`, `clarification`):

- **`SchemaAmbiguityDetector`** needs no text-to-SQL model. Among the tables (and, separately, the columns) most similar to the question, it looks for two near-duplicates that match the question about equally well (within `margin`). Tables are compared as `name: columns`. Columns of the same table are compared by name, and columns of different tables together with their table name, so a name many tables share (`stadium.name`, `singer.name`) doesn't look like a duplicate. Key-like columns (`*_id`) are skipped. It uses the same embedder as retrieval.
- **`CandidateAmbiguityDetector`** works with any `TextToSQLModel`. It asks for the top `top_n` SQL candidates, reduces each to the tables and columns it uses (`approach3_linking.labels.extract_links`), and flags the question when they differ. The clarification asks about the first difference.

```python
from common import paths
from common.schema import load_schemas
from shared.ambiguity import CandidateAmbiguityDetector, SchemaAmbiguityDetector
from shared.retrieval import SentenceTransformerEmbedder

schema = load_schemas(paths.tables_json("spider", "dev"))[db_id]

result = SchemaAmbiguityDetector(SentenceTransformerEmbedder()).check(question, schema, evidence)
result = CandidateAmbiguityDetector(top_n=2).check_model(model, question, db_id, schema, evidence)
if result.ambiguous:
    print(result.clarification)
```

### Evaluating on AmbiQT

```bash
python -m shared.eval_ambiguity --detector schema
python -m shared.eval_ambiguity --detector candidates --candidates outputs/cands.jsonl
python -m shared.eval_ambiguity --detector combined --candidates outputs/cands.jsonl --combine either
```

AmbiQT keeps Spider's questions word for word and makes the *schema* ambiguous: column synonyms (`artist_name` / `performer_name`), table synonyms (`artist` / `performer`), a table split in two (`singer` + `singer_country`), and an extra table of precomputed aggregates (`singer_age.avg_age`). Positives are the 3,046 AmbiQT validation questions on their ambiguous schemas. Negatives are the same 992 distinct questions on the original Spider schemas, names only, since AmbiQT's schemas have no types or keys. The schema detector's threshold is tuned on AmbiQT train (500 questions per type, seed 42) for the best recall minus false positive rate. Best F1 would flag almost everything, because AmbiQT has about three ambiguous questions per original one.

| Column | Meaning |
|--------|---------|
| AUC | how well the score separates ambiguous from original questions (0.5 = chance) |
| recall | % of ambiguous questions flagged |
| right pair | % of flagged questions whose two alternatives are the two readings of the gold queries |

Schema detector, all-MiniLM-L6-v2, threshold 0.846 (tuned):

| Ambiguity type | n | AUC | recall | right pair |
|----------------|--:|----:|-------:|-----------:|
| column synonyms | 1,240 | 0.518 | 11.0% | 18.2% |
| table synonyms | 1,417 | 0.852 | 67.5% | 89.2% |
| table split | 288 | 0.898 | 78.5% | 96.0% |
| precomputed aggregates | 101 | 0.840 | 59.4% | 33.3% |
| all | 3,046 | 0.720 | 45.3% | 80.9% |

It flags 14.1% of the original questions by mistake, for a balanced accuracy of 65.6%. It works for the three table-level kinds but is at chance on column synonyms: the embedding model sees real synonym pairs (`surname` / `family_name`) as *less* alike than ordinary pairs (`first_name` / `last_name`), and only the question's meaning tells "either one" from "both needed". That is the job of the candidate detector. Three ways of comparing columns were tried and compared on these validation numbers, so they are slightly optimistic; the threshold itself was tuned on train only.

**Candidate detector.** The candidates JSONL has `{"id": ..., "candidates": [sql, ...]}`, best first, with the AmbiQT ids for the ambiguous questions and the Spider dev ids for the originals. The model has to see AmbiQT's ambiguous schemas, which `--write-tables outputs/ambiqt_tables.json` writes in tables.json format, one entry per question with its id as `db_id`.

Candidates from the approach 1 model (Qwen3-1.7B, SFT + DPO; run by Harsh): 8 samples per question at temperature 1.0, duplicates removed, most frequent first. AmbiQT questions were run on the ambiguous schemas (names only), Spider dev questions on the original schemas. No threshold: a question is flagged when the top `n` candidates use different tables or columns.

```bash
python -m shared.eval_ambiguity --detector candidates --candidates outputs/approach3/ambiqt_candidates.jsonl --top-n 2
```

| Ambiguity type | n | AUC (top 2) | recall (top 2) | right pair (top 2) | recall (top 3) |
|----------------|--:|----:|-------:|-----------:|-------:|
| column synonyms | 1,240 | 0.594 | 38.2% | 13.7% | 50.8% |
| table synonyms | 1,417 | 0.634 | 46.2% | 17.9% | 60.6% |
| table split | 288 | 0.549 | 29.2% | 14.3% | 42.0% |
| precomputed aggregates | 101 | 0.616 | 42.6% | 37.2% | 51.5% |
| all | 3,046 | 0.609 | 41.2% | 16.7% | 54.6% |

It flags 19.4% of the original questions by mistake with the top 2 candidates (balanced accuracy 60.9%), and 25.2% with the top 3 (64.7%). 44 original questions had no candidates and are left out. Compared with the schema detector it is much better on column synonyms (38.2% against 11.0% recall) and worse on the table-level kinds, and it rarely names the right pair. The two catch different cases.

**Combined detector.** `combine()` (or `CombinedAmbiguityDetector`) runs both and joins them. Each score is divided by its own threshold (0.846 for the schema detector, 0.5 for the candidates), so both flag at 1.0. `either` flags when one of them flags (the larger score); `both` only when both do (the smaller score). The schema detector's pair is used for the clarification when it flagged, since it names the right pair far more often.

```bash
python -m shared.eval_ambiguity --detector combined --candidates outputs/approach3/ambiqt_candidates.jsonl --combine either
```

| Ambiguity type | n | AUC (either) | recall (either) | right pair (either) | recall (both) | right pair (both) |
|----------------|--:|----:|-------:|-----------:|-------:|-----------:|
| column synonyms | 1,240 | 0.609 | 42.9% | 16.0% | 6.4% | 21.5% |
| table synonyms | 1,417 | 0.801 | 82.0% | 76.9% | 31.7% | 89.3% |
| table split | 288 | 0.791 | 84.7% | 90.2% | 22.9% | 93.9% |
| precomputed aggregates | 101 | 0.789 | 79.2% | 33.8% | 22.8% | 34.8% |
| all | 3,046 | 0.721 | 66.3% | 60.7% | 20.3% | 79.1% |

`either` flags 28.3% of the original questions by mistake, for a balanced accuracy of 69.0%: the best of the three, with recall up from 45.3% to 66.3%. The cost is twice the false flags of the schema detector and a lower right-pair rate, because the questions only the candidates catch come with the candidates' pair. `both` is the cautious setting: 4.3% false flags and 79.1% right pair, but it finds only 20.3% (balanced accuracy 58.0%). The 44 original questions without candidates are judged by the schema detector alone.

## Self-correction loop (`shared/self_correction.py`)

Runs the generated SQL and reacts when it fails (error or timeout; an empty result counts only with `empty_is_failure=True`). Owner: Harsh.

```python
from shared.self_correction import self_correct
sql, attempts = self_correct(model, question, db_id, db_path, evidence)
```

- **reprompt:** the model gets its failed query and the error and writes a new one, at most 2 times. Used when the model has a `repair(question, db_id, failed_sql, error, evidence)` method. Approach 1 has one.
- **fallback:** the model is asked for several candidates and the first one that runs is used. Works with every `TextToSQLModel`, so T5 and approach 3 go through this one.

`attempts` lists every query tried and what went wrong with it. For a whole predictions file that already has a `candidates` list per question:

```bash
python -m shared.self_correction --pred outputs/x.jsonl --dataset spider --split dev --out outputs/x__sc.jsonl
```

Approach 1 has a batched GPU version of the reprompt strategy in `approach1_qwen/self_correct_run.py`. On dev it adds 0.6 points on Spider and 1.1 on BIRD to the SFT + DPO model (rows `sft_dpo+self_correction` in `results/results.csv`).
