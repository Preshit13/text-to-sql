# Report sections: Approach 3, ambiguity check, larger model reference

Draft text for the final report (Kanad's sections). Numbers come from `results/results.csv`, `approach3_linking/README.md`, and `shared/README.md`; regenerate the error analysis with `python -m approach3_linking.error_analysis --data spider_dev`. All results are single runs with seed 42.

## 1. Approach 3: schema linking with a small generator

### Method

Real databases contain many tables and columns, most of them irrelevant to a given question, and a small model given the whole schema is easily distracted. Approach 3 splits the task in two. A **schema linking classifier** first scores every table and column for relevance; a **pruning** step keeps the relevant part of the schema; a **small generator** then writes SQL from the question and the pruned schema only.

**Classifier.** A cross-encoder (RoBERTa-base, all weights fine-tuned) reads the question, with BIRD's evidence appended as a hint, together with one schema item: either a table (`table T with columns a, b, ...`) or a column (`column c of table T, type t`). It outputs the probability that the gold SQL uses that item. Labels come from parsing the gold SQL with sqlglot (`approach3_linking/labels.py`), resolving aliases and subqueries. Positives are rare (about 25% of tables and 10% of columns on Spider train), so each question contributes every table, every used column, and 12 sampled unused columns, half of them from used tables as hard negatives, and the positive class gets a loss weight of 2. Training: Spider train + BIRD train, 2 epochs, learning rate 2e-5, batch 64.

**Pruning.** A table is kept if it scores at least 0.02, or if one of its columns scores at least 0.5; the best table is always kept. A table with foreign keys to two kept tables is kept as a *bridge*, since questions rarely mention join tables. Inside kept tables, columns scoring at least 0.01 are kept, plus the key columns needed for joins. The low cutoffs were chosen on the validation splits to favor recall, because a missing column cannot be recovered later.

**Generator.** Qwen2.5-Coder-0.5B-Instruct fine-tuned with LoRA (rank 64, 35.2 M trained weights; learning rate 2e-4, 3 epochs). To make it robust to imperfect pruning, it is trained on the gold tables and columns plus 0 to 2 random extra tables and 1 to 4 random extra columns per table.

### Results

Execution accuracy (%) on the dev sets:

| Setting | Spider dev | BIRD dev |
|---------|-----------:|---------:|
| Full schema (same generator, trained and run without linking) | 61.5 | 33.6 |
| Linked schema | 65.8 | 32.6 |
| Linked schema + fallback to a sampled query that runs | 68.3 | 36.1 |
| Gold tables and columns (oracle linking) | 74.0 | 50.2 |

Exact match on Spider dev: 58.5 (full schema), 62.6 (linked), 64.5 (fallback), 72.2 (oracle).

Linking helps on Spider (+4.3 points over the full schema) but not on BIRD (-1.0). The classifier keeps every gold table for 98.7% of Spider dev questions but only 92.3% of BIRD dev questions, and every gold column for 95.1% and 74.9%. BIRD's larger schemas and less literal column names make linking harder, and when the pruned schema misses something the generator can rarely recover (BIRD dev accuracy 37.1% when the pruned schema is complete, 19.2% when it is not). With gold links, the 0.5B generator reaches 74.0 / 50.2, close to the 1.7B model of Approach 1 (74.4 / 48.4 with SFT + DPO).

### Schema-view voting

A pipeline that commits to one pruned schema cannot repair a pruning mistake. Since the classifier already produces a score for every item, cutting the same scores at different thresholds gives several *views* of the schema at no extra cost: tight (0.5 / 0.5), default (0.02 / 0.01), loose (0.002 / 0.001), and the full schema. The generator writes one greedy query per view; all four are executed and the result most views agree on is returned (ties go to the default view). As a control with the same budget, we use self-consistency: four sampled queries (temperature 0.7) on the default view, with the same voting rule.

| Setting | Queries / question | Spider dev | BIRD dev | Spider val | BIRD val |
|---------|---:|---:|---:|---:|---:|
| One view (default) | 1 | 65.8 | 32.6 | 71.3 | 46.0 |
| 4 samples, one view (control) | 4 | 69.5 | 36.2 | 73.3 | 46.2 |
| 4 schema views | 4 | 70.0 | 37.7 | 76.0 | 54.8 |
| 4 views, full view from the full-schema generator | 4 | 71.0 | 39.8 | 75.3 | 54.0 |

Views beat the single view by 4.2 (Spider dev) and 5.1 (BIRD dev) points, but the equal-budget control by only 0.5 and 1.6 (2.7 and 8.6 on val); with one run per setting, the Spider dev difference is within noise. The gain is concentrated where linking failed: on questions whose default view misses a gold item, views raise accuracy from 21.6% to 33.3% (Spider dev) and from 19.2% to 26.0% (BIRD dev), while sampling barely helps (25.5% and 20.8%). On questions the linker got right, views and sampling perform the same. Agreement is also a useful confidence signal: when all four views agree, the answer is correct 88.1% (Spider dev) and 66.5% (BIRD dev) of the time. Running a single view when the linker looks certain and four views otherwise saves queries but loses most of the gain (67.1 / 35.8), because the linker's certainty does not predict correctness.

Generating from several schema versions is not new: XiYan-SQL, N-rep, and RSL-SQL do so with large models and an LLM-based selector. Our question is narrower: for a small generator with a fixed query budget, is schema-view diversity a better use of that budget than sampling diversity?

### Error analysis

We compared settings question by question on Spider dev (`approach3_linking/error_analysis.py`).

- **Linking vs. generator errors.** Of the 354 questions the linked setting gets wrong, 114 (32%) are answered correctly with gold links: these are linking errors. The other 240 (68%) are wrong even with gold links: generator errors. On Spider, the generator is therefore the larger source of error; on BIRD, where linking loses 17.6 points against gold links, the linker is.
- **How linking fails.** The typical linking error looks like a needed column missing from the pruned schema, after which the generator invents a plausible name. For "What is the name and capacity for the stadium with the highest average attendance?", the model writes `ORDER BY average` with gold links but `ORDER BY avg`, a column that does not exist, with the linked schema. With gold links, "no such column" errors fall from 95 to 45. (The per-question linker scores were not kept, so we infer the missing column from the error rather than observe it.)
- **Linking vs. the full schema.** 120 questions are right only with the linked schema and 76 only with the full schema: linking removes distractors more often than it removes needed items, for a net gain of 44 questions.
- **Errors that run.** 246 of the 354 wrong answers execute and return wrong rows (wrong column, condition, or aggregation); 108 fail to execute, mostly "no such column" (95). Failures are uneven across databases: `car_1` alone accounts for 40 of the 108 execution failures.
- **Voting** fixes 45 questions and breaks one.
- **Difficulty.** Accuracy falls from easy to extra-hard questions in every setting (linked: 82.3, 67.3, 55.7, 47.6; with views: 87.9, 71.1, 58.0, 53.0). The 7B reference model's lead is largest on hard and extra-hard questions (72.4 and 62.0).

### Limitations

Each setting was run once with seed 42, without confidence intervals. BIRD val is small (409 questions, 4 databases), so its large gains should not be quoted alone. The view thresholds were fixed before seeing results and were not tuned. Exact match is reported for Spider only.

## 2. Ambiguity check

### Method

A question can fit more than one reading of a schema, for example when a database has both `artist` and `performer`. Instead of guessing, the system should ask a clarifying question such as *Did you mean "artist" or "performer"?*. We built two detectors (`shared/ambiguity.py`) that return a flag, a score, the two competing schema items, and a clarifying question.

- **Schema detector.** Needs no text-to-SQL model. Using sentence embeddings, it looks among the tables and columns most similar to the question for two near-duplicates that match the question about equally well. Columns shared by many tables (`name`) and key columns are handled so they are not mistaken for duplicates.
- **Candidate detector.** Works with any text-to-SQL model. It compares the tables and columns used by the model's top-n SQL candidates and flags the question when they differ.

### Evaluation

We use AmbiQT, which keeps Spider's questions word for word but makes the schema ambiguous in four ways: column synonyms, table synonyms, a table split in two, and an added table of precomputed aggregates. The 3,046 AmbiQT validation questions are positives; the same questions on the original Spider schemas are negatives. The schema detector's threshold is tuned on AmbiQT train. We report AUC, recall, and *right pair* (the share of flagged questions whose two alternatives are exactly the two readings).

| Ambiguity type | n | Schema: AUC | Schema: recall | Schema: right pair | Candidates: AUC | Candidates: recall | Candidates: right pair |
|---|--:|--:|--:|--:|--:|--:|--:|
| Column synonyms | 1,240 | 0.518 | 11.0% | 18.2% | 0.594 | 38.2% | 13.7% |
| Table synonyms | 1,417 | 0.852 | 67.5% | 89.2% | 0.634 | 46.2% | 17.9% |
| Table split | 288 | 0.898 | 78.5% | 96.0% | 0.549 | 29.2% | 14.3% |
| Precomputed aggregates | 101 | 0.840 | 59.4% | 33.3% | 0.616 | 42.6% | 37.2% |
| All | 3,046 | 0.720 | 45.3% | 80.9% | 0.609 | 41.2% | 16.7% |

Candidates come from the Approach 1 model (8 samples at temperature 1.0, top 2 compared). The schema detector flags 14.1% of unambiguous questions by mistake (balanced accuracy 65.6%); the candidate detector flags 19.4% (60.9%), or 25.2% with the top 3 candidates, where its recall rises to 54.6%.

### Discussion

The two detectors are complementary. The schema detector is strong on table-level ambiguity and usually names the right pair, but is at chance on column synonyms: embeddings judge true synonym pairs (`surname` / `family_name`) *less* similar than ordinary pairs (`first_name` / `last_name`), and only the question's meaning separates "either one" from "both needed". The candidate detector catches column synonyms far better (38.2% vs. 11.0% recall) because the model's samples actually split between the two columns, but it rarely names the right pair.

We therefore combined them: each score is divided by its own threshold, and the question is flagged when either detector flags it (`either`) or only when both do (`both`). The schema detector's pair is used when it flagged.

| Combined | AUC | Recall | Right pair | False flags | Balanced accuracy |
|---|--:|--:|--:|--:|--:|
| Schema only | 0.720 | 45.3% | 80.9% | 14.1% | 65.6% |
| Candidates only (top 2) | 0.609 | 41.2% | 16.7% | 19.4% | 60.9% |
| Either | 0.721 | 66.3% | 60.7% | 28.3% | 69.0% |
| Both | 0.625 | 20.3% | 79.1% | 4.3% | 58.0% |

`Either` gives the best balanced accuracy and raises recall by 21 points (column synonyms 11.0% to 42.9%, table synonyms 67.5% to 82.0%), at the cost of twice the false flags. `Both` is the cautious choice when asking the user needlessly is expensive: it rarely flags an unambiguous question but misses most ambiguous ones. Which to use depends on how costly an unnecessary clarifying question is compared with a wrong answer.

## 3. Larger model reference

As a reference point for the three trained approaches, we ran an off-the-shelf larger model, Qwen2.5-Coder-7B-Instruct, without any training, using the same prompt as Approach 1 with greedy decoding and the full schema.

| Model | Trained? | Spider dev | BIRD dev |
|-------|---|-----------:|---------:|
| Qwen2.5-Coder-7B, zero-shot | no | 77.4 | 51.4 |
| Ensemble: vote over the three approaches | yes | 77.3 | 50.1 |
| Approach 1: Qwen3-1.7B, SFT + DPO + self-correction | yes | 75.0 | 49.5 |
| Approach 3 with 4 schema views (0.5B generator) | yes | 71.0 | 39.8 |
| Approach 2: FLAN-T5-base, Spider + BIRD, self-correction | yes | 67.2 | 29.4 |

The untrained 7B model is ahead of every single trained approach, but by only 2.4 and 1.9 points over the 1.7B Approach 1 model, a model about four times smaller. A vote over the three trained approaches (Approach 1, Approach 2 with self-correction, Approach 3 with fallback) matches the 7B model on Spider dev and comes within 1.3 points on BIRD dev. Its exact match on Spider dev (56.4) is lower than Approach 3's (65.5 with views), even though its execution accuracy is higher: without fine-tuning, it writes correct queries in a different style from Spider's gold SQL.

## Who did what (for the contribution statement)

To be checked with Harsh and Preshit before it goes into the report.

Kanad planned Approach 3 and designed the ambiguity check, wrote the linking labels, the ambiguity detectors and their AmbiQT evaluation, ported the Approach 3 code into the repository, re-scored the Spider results, and wrote the error analysis. Harsh implemented and ran the Approach 3 training and experiments (classifier, generator, schema-view voting) and the 7B reference on his GPUs, and produced the Approach 1 candidates for the candidate detector. The reported Approach 3 numbers come from Harsh's runs. `model.py` can load his checkpoints directly with his prompt format (`configs/linking_spiderbird_harsh.yaml`); the repository's own generator configuration (`configs/linking_spiderbird_qwen05b.yaml`) follows his settings but has not been trained.
