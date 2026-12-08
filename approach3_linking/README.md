# approach3_linking/

Approach 3: a **BERT-style schema linking classifier** combined with a **separate small SQL generator**.

Owner: Kanad. The GPU runs (classifier, generator, results) were done by Harsh on his Modal account (A10G), with his code ported here as noted below.

## Idea

Real databases have many tables and columns, and most of them are irrelevant to any one question. Instead of giving a small model the whole schema, a classifier first picks the tables and columns the question needs. The generator then writes SQL from the question plus that pruned schema, which is shorter and less distracting.

```
question + full schema
        │
        ▼
schema linking classifier ──► relevance score for every table and column
        │
        ▼
pruning ──► keep the high-scoring tables and columns (+ join keys and bridge tables)
        │
        ▼
small SQL generator (question + pruned schema [+ BIRD evidence]) ──► SQL
```

## Files

| File | Purpose |
|------|---------|
| `labels.py` | `extract_links(sql, schema)`: the tables and columns a gold query uses (training labels) |
| `classifier.py` | The linking classifier: training pairs, training, scoring every table and column |
| `prune.py` | `pick(scores, schema, tau_t, tau_c)`: scores to a `{table: [columns]}` subset for `serialize_schema(subset=...)`, and linking quality |
| `views.py` | Schema-view voting: run several predictions per question, keep the answer most of them agree on |
| `tests/` | pytest tests; none of them needs a model or a GPU |

`classifier.py`, `prune.py`, and `views.py` are ported from Harsh's code to the repo's modules (`common.paths`, `common.schema`, `eval.sql_exec`, and `labels.py` for the labels). The method and settings are his. `views.py` was checked against his runs: on Spider dev it reproduces all three vote results (70.02, 70.99, 69.54).

Not here yet: the **generator** and an end-to-end `TextToSQLModel` (`model.py`). Harsh's generator reuses his approach 1 training and prompt code (`approach1_qwen`), which is not in the repo yet. The checkpoints (linker about 500 MB, each generator adapter about 140 MB) are on Harsh's Modal volume.

## Method

**Classifier.** Cross-encoder `roberta-base` over `question (+ " Hint: " evidence)` and one schema item: `table T with columns a, b, ...` (first 25 columns) or `column c of table T, type t`. All weights trained, 2 epochs, learning rate 2e-5, batch 64, max length 256, loss weight 2 on the positive class. Per question it sees every table, every used column, and 12 sampled unused columns (half from used tables). Trained on Spider train + BIRD train, about 40 minutes on an A10G.

```bash
python -m approach3_linking.classifier train --data spider_train,bird_train --out checkpoints/linker
python -m approach3_linking.classifier score --ckpt checkpoints/linker --data spider_dev --out outputs/approach3/link_spider_dev.jsonl
python -m approach3_linking.prune --scores outputs/approach3/link_spider_dev.jsonl --data spider_dev
```

**Pruning.** A table is kept if it scores at least 0.02 or one of its columns scores at least 0.5; the best table is always kept; a table with foreign keys to two kept tables is kept as a bridge. Inside kept tables, columns scoring at least 0.01 are kept, plus key columns. The cutoffs were picked on val and favor recall. At these cutoffs:

| Split | Questions with all gold tables kept | Questions with all gold columns kept |
|-------|------:|------:|
| Spider dev | 98.7% | 95.1% |
| BIRD dev | 92.3% | 74.9% |

For comparison, the embedding retrieval in `shared/` keeps all gold tables for 100% of Spider dev and 92.7% of BIRD dev questions (adaptive, 512 tokens).

**Generator.** `Qwen/Qwen2.5-Coder-0.5B-Instruct` with LoRA (rank 64, alpha 128, 35.2 M trained weights), learning rate 2e-4, 3 epochs, about 10 minutes. It is a change from the planned `flan-t5-small`, to reuse the approach 1 training code. It is trained on the gold tables and columns plus 0 to 2 random extra tables and 1 to 4 random extra columns per table, so it learns to ignore extras.

## Results

Execution accuracy (%), single run, seed 42. Spider dev numbers were re-scored with `eval/` from Harsh's prediction files; BIRD dev numbers are Harsh's (BIRD is not downloaded on every machine). All rows, including exact match, are in `results/results.csv` with `approach = linking`.

| Setting | Spider dev | BIRD dev |
|---------|-----------:|---------:|
| Full schema (ablation: generator trained and run on the full schema) | 61.5 | 33.6 |
| Linked schema | 65.8 | 32.6 |
| Linked schema + fallback (if the query fails, the first sampled query that runs) | 68.3 | 36.1 |
| Gold tables and columns (oracle) | 74.0 | 50.2 |

- Linking helps on Spider (+4.3) and not on BIRD (-1.0).
- With gold links the 0.5B generator reaches 74.0 / 50.2, close to approach 1's 1.7B model, so **the linker is the bottleneck**, not the generator. On BIRD dev, accuracy is 37.1% when the pruned schema keeps everything the gold query needs and 19.2% when it misses something.

### Schema-view voting (extra experiment)

The pipeline commits to one pruned schema, and a pruned-away table can't be repaired later. So the same linker scores are cut four ways ("views"), the generator writes one greedy query per view, and the answer most views agree on wins (ties go to the default view). No extra training.

| View | Table cutoff | Column cutoff |
|------|-----:|-----:|
| Default | 0.02 | 0.01 |
| Loose | 0.002 | 0.001 |
| Tight | 0.5 | 0.5 |
| Full | whole schema | whole schema |

The control is self-consistency with the same budget: 4 samples (temperature 0.7) on the default view, same voting rule.

| Setting | Queries per question | Spider dev | BIRD dev | Spider val | BIRD val |
|---------|---:|---:|---:|---:|---:|
| One view (default) | 1 | 65.8 | 32.6 | 71.3 | 46.0 |
| Control: 4 samples on one view | 4 | 69.5 | 36.2 | 73.3 | 46.2 |
| 4 schema views | 4 | 70.0 | 37.7 | 76.0 | 54.8 |
| 4 views, full view from the full-schema generator | 4 | 71.0 | 39.8 | 75.3 | 54.0 |
| 4 views + 4 samples | 8 | 69.8 | 38.8 | 76.7 | 55.0 |

Where the gain comes from (dev, Spider / BIRD):

| Questions | Count | One view | 4 samples | 4 views |
|-----------|---:|---:|---:|---:|
| Default view keeps all gold tables and columns | 983 / 1,149 | 68.1 / 37.1 | 71.8 / 41.3 | 71.9 / 41.7 |
| Default view misses something | 51 / 385 | 21.6 / 19.2 | 25.5 / 20.8 | 33.3 / 26.0 |

- Views add 4.2 (Spider dev) and 5.1 (BIRD dev) points over one view, but only 0.5 and 1.6 over the equal-budget control (2.7 and 8.6 on val). With one run per setting, the Spider dev difference is within noise.
- The split table is the clear result: when the linker got everything, views and samples do the same; when it missed something, sampling barely helps and views recover part of it.
- Agreement works as a confidence score: when all 4 views agree the answer is right 88.1% (Spider dev) and 66.5% (BIRD dev) of the time.
- Did not work: using one view when the tight and loose views keep the same tables ("linker is sure") and four otherwise gives 67.1 / 35.8 with 1.9 / 2.4 queries per question. Linker certainty doesn't predict whether the query is right.
- Related work: XiYan-SQL (arXiv 2507.04701), N-rep (arXiv 2505.14174), and RSL-SQL (arXiv 2411.00073) also generate from several schema versions, with large models and an LLM selector. What is tested here is narrower: whether schema-view diversity is a better use of a fixed query budget than sampling diversity for a small generator. Not a claim to be first.

### Caveats

- One run per setting, seed 42, no confidence intervals. BIRD val is small (409 questions, 4 databases), so its gains should not be quoted alone.
- The view cutoffs (tight, loose) were fixed before looking at results and not tuned.
- Harsh's run built the training labels with his own label code, not `labels.py`. On Spider the two give the same tables for every query and the same columns for about 98.5% of queries (his version also counts an unqualified column for every table in the query that has it).
- The val-split view results and the split tables above come from Harsh's runs; the val predictions are not in the repo.
