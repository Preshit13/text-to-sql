# text-to-sql

A team NLP course project comparing three trained approaches to text-to-SQL on the **Spider** and **BIRD** benchmarks:

1. **Qwen 1.7B + SFT, then DPO**: a decoder-only LLM trained with supervised fine-tuning and then preference optimization.
2. **T5 full fine-tuning**: an encoder-decoder model fine-tuned end to end.
3. **Schema linking + small generator**: a BERT-style classifier picks the relevant tables and columns, then a separate small model writes the SQL.

All three approaches implement one inference interface (`common/interface.py`). That lets them share a single evaluation harness, a set of shared components (table/example retrieval, a self-correction loop, an ambiguity check), and one demo app.

## Repository layout

```
.
├── data/               # Spider and BIRD datasets (git-ignored; see data/README.md)
├── common/             # Shared interface (TextToSQLModel) and common utilities
├── approach1_qwen/     # Approach 1: Qwen 1.7B, SFT then DPO
├── approach2_t5/       # Approach 2: T5 full fine-tuning
├── approach3_linking/  # Approach 3: schema linking classifier + SQL generator
├── shared/             # Retrieval, self-correction loop, ambiguity check
├── eval/               # Evaluation harness and metrics
├── demo/               # Demo app
├── results/            # results.csv, the single results table
├── configs/            # YAML experiment configs (see configs/example.yaml)
├── report/             # Final report, figures, and tables
└── requirements.txt
```

Each folder has its own README with more detail.

## Setup

```bash
python -m venv .venv

# Activate the environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Then download the datasets by following [data/README.md](data/README.md).

> `torch` may need a CUDA-specific install command for your machine. See https://pytorch.org/get-started/locally/.

## Conventions

- **Interface:** every approach subclasses `TextToSQLModel` and implements `predict(question, db_id, evidence=None, num_candidates=1) -> list[str]`.
- **Configs:** each run comes from a YAML file in `configs/`. The default seed is 42.
- **Results:** every reported number goes in as a row in `results/results.csv`, and is produced by the shared harness in `eval/`.
- **Not committed:** datasets, checkpoints, model weights, and `outputs/`. These are git-ignored.

## Team workflow

- `main` should always be in a working state. Do not push directly to `main`.
- Each person works on their own branch, e.g. `qwen-sft`, `t5-baseline`, or `linking-classifier`:
  ```bash
  git checkout main
  git pull
  git checkout -b <your-branch>
  ```
- Commit often, then push your branch and open a **pull request** into `main`.
- Get at least one teammate to review the PR before merging. Changes to `common/`, `eval/`, or `shared/` affect everyone, so call them out in the PR description.
- Before opening a PR, pull in the latest `main` (merge or rebase) and fix any conflicts on your branch.
