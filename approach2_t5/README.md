# approach2_t5/

Approach 2: full fine-tuning of a **T5 encoder-decoder** model.

Planned contents:

- Input serialization (question, schema, and BIRD evidence) and SQL targets
- Full fine-tuning script
- Decoding: beam search to return `num_candidates` SQL strings
- A `TextToSQLModel` subclass (see `common/interface.py`) for inference

Owner: Preshit
