# results/

Final experiment results, committed to the repo.

`results.csv` is the single results table. Add one row per metric per run:

| column     | meaning                                                                      |
|------------|------------------------------------------------------------------------------|
| `approach` | `qwen`, `t5`, or `linking`                                                   |
| `dataset`  | `spider` or `bird`                                                           |
| `setting`  | the configuration, e.g. `base`, `+retrieval`, `+self_correction`             |
| `metric`   | e.g. `execution_accuracy`, `exact_match`                                     |
| `value`    | the number                                                                   |
| `date`     | `YYYY-MM-DD`                                                                 |
| `notes`    | the config file, checkpoint, or anything else needed to reproduce the run    |

Add rows; do not edit existing ones. Big artifacts such as prediction dumps and checkpoints do not go here. Put them in `outputs/` or `checkpoints/`, which are git-ignored.
