# approach1_qwen/

Approach 1: **Qwen 1.7B**, trained with supervised fine-tuning (SFT) and then Direct Preference Optimization (DPO).

Planned contents:

- Prompt formatting (question, schema, and BIRD evidence)
- SFT training script
- DPO training script, including how preference pairs are built
- A `TextToSQLModel` subclass (see `common/interface.py`) for inference

Owner: Harsh
