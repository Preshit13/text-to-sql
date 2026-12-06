# common/

Interfaces and utilities that every approach depends on.

- `interface.py`: the abstract `TextToSQLModel` class. Every approach implements `predict(question, db_id, evidence=None, num_candidates=1) -> list[str]`, so the eval harness, the shared components, and the demo can call any approach the same way.
- `schema.py`: loads Spider/BIRD `tables.json` files and turns a schema into model input text. Options cover column types, primary and foreign keys, sample values, and serializing only a subset of tables and columns. Run `python -m common.schema` from the repo root to see examples.

Put code here only if all three approaches use it. Keep it small and stable. Changes to the interface affect everyone, so discuss them with the team before merging.

Data pieces (Phase 0):
- `paths.py`: where the data files are (`db_path`, `tables_json`, `jsonl_path`). Set `TEXT2SQL_DATA_DIR` to move the data off the repo folder.
- `io_utils.py`: `read_jsonl`, `write_jsonl`.
- `download_data.sh` and `get_ranges.py`: download Spider, BIRD, AmbiQT and the official Spider eval script.
- `build_jsonl.py`: converts everything to the shared JSONL format and makes the validation slices. See [data/README.md](../data/README.md#shared-format-dataprocessedjsonl) for the format and the files it writes.
