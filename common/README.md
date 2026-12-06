# common/

Interfaces and utilities that every approach depends on.

- `interface.py`: the abstract `TextToSQLModel` class. Every approach implements `predict(question, db_id, evidence=None, num_candidates=1) -> list[str]`, so the eval harness, the shared components, and the demo can call any approach the same way.

Put code here only if all three approaches use it. Keep it small and stable. Changes to the interface affect everyone, so discuss them with the team before merging.
