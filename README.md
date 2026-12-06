# text-to-sql

A team NLP course project comparing three trained approaches to text-to-SQL on the **Spider** and **BIRD** benchmarks (with **AmbiQT** for evaluating ambiguous questions):

1. **Qwen 1.7B + SFT, then DPO**: a decoder-only LLM trained with supervised fine-tuning and then preference optimization.
2. **T5 full fine-tuning**: an encoder-decoder model fine-tuned end to end.
3. **Schema linking + small generator**: a BERT-style classifier picks the relevant tables and columns, then a separate small model writes the SQL.

All three approaches implement one inference interface (`common/interface.py`). That lets them share a single evaluation harness, a set of shared components (table/example retrieval, a self-correction loop, an ambiguity check), and one demo app.

## Repository layout

```
.
├── data/               # Spider, BIRD, and AmbiQT datasets (git-ignored; see data/README.md)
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

We all use **Python 3.12** (also recorded in `.python-version`), so results and dependency versions match across machines. On Colab, Kaggle, or Discovery, check `python --version` and use 3.12 if it is offered.

```bash
# macOS / Linux:
python3.12 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell):
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Then download the datasets by following [data/README.md](data/README.md), and check that the tests pass:

```bash
python -m pytest
```

> `torch` may need a CUDA-specific install command for your machine. See https://pytorch.org/get-started/locally/.

### GPU access

Training needs a GPU. Each of us uses one of these:

- **Discovery cluster** (Northeastern Research Computing): request an account through Research Computing, then run training as batch jobs on a GPU partition. Clone the repo and create the environment on the cluster itself.
- **Google Colab**: clone the repo in the notebook, and save checkpoints and `outputs/` to Google Drive, since the runtime's disk is wiped when it disconnects.
- **Kaggle**: upload the datasets as a private Kaggle dataset and turn on a GPU accelerator in the notebook settings. GPU time has a weekly quota.

Wherever you train, start the run from a config file in `configs/`, so it can be reproduced on another machine.

## Conventions

- **Interface:** every approach subclasses `TextToSQLModel` and implements `predict(question, db_id, evidence=None, num_candidates=1) -> list[str]`.
- **Configs:** each run comes from a YAML file in `configs/`. The default seed is 42.
- **Results:** every reported number goes in as a row in `results/results.csv`, and is produced by the shared harness in `eval/`.
- **Data:** every approach reads the shared JSONL format described in [data/README.md](data/README.md#shared-format-dataprocessedjsonl). Load files and find databases with `common/paths.py` and `common/io_utils.py`.
- **Schema text:** build model input from a schema with `common/schema.py`, so all approaches see the same format.
- **Not committed:** datasets, checkpoints, model weights, and `outputs/`. These are git-ignored.

## Project phases and owners

**Phase 0: common setup.** All three approaches depend on it.

| Piece | Owner | Where |
|-------|-------|-------|
| Repo structure and conventions | Kanad | this README and the folder READMEs |
| Schema serialization | Preshit | `common/schema.py` |
| Data download and shared format | Harsh | `common/`, `data/README.md` |
| SQL execution and evaluation | Harsh | `eval/` |

Phase 0 is done when everyone can load the data in the shared format and a predictions file that copies the gold SQL scores 100% in the eval script.

**After Phase 0: approaches.** Each person builds their approach in their own folder: Harsh (`approach1_qwen/`), Preshit (`approach2_t5/`), Kanad (`approach3_linking/`).

**Shared components.** One owner each, in `shared/` and `demo/`:

| Component | Owner |
|-----------|-------|
| Retrieval of tables and similar examples | Preshit |
| Self-correction loop | Harsh |
| Ambiguity check | Kanad |
| Larger model reference (optional) | Kanad |
| Demo app | Preshit |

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
