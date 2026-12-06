## What this PR does

<!-- One or two sentences. Link the part of the plan it covers. -->

## Affects shared code?

<!-- Changes to common/, eval/, or shared/ affect everyone. Say what changed and whether anyone needs to update their code. -->

- [ ] No, only my own approach folder
- [ ] Yes (explain below)

## Checklist

- [ ] Branched from the latest `main`, and merged or rebased `main` again before opening this PR
- [ ] `python -m pytest` passes
- [ ] No datasets, `.sqlite` files, checkpoints, model weights, or `outputs/` are committed
- [ ] New runs use a config in `configs/` named `<approach>_<dataset>_<description>.yaml`, seed 42
- [ ] Models are called only through `TextToSQLModel.predict` (see `common/interface.py`)
- [ ] New numbers are added as rows in `results/results.csv` (existing rows are not edited), produced by the `eval/` harness
- [ ] READMEs are updated if this changes how something is used

## How to test

<!-- Commands a reviewer can run to check this works. -->
