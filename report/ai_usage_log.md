# AI usage log

A running record of where AI tools were used in this project. It feeds the AI Usage Declaration in the final report. Everyone adds rows for their own work, in date order, when the work is committed.

Columns:

- **Who**: the team member responsible for the work.
- **Tool**: the tool and model, e.g. "Claude Code (Claude Opus 5.5)".
- **What the AI did**: what it wrote, changed, or suggested.
- **What I did**: how the output was checked, changed, or written by hand.
- **Where**: files, PR, or commit.

Follow the course AI policy and the implementation plan's list of what must be hand-written for each approach. Be able to explain every line you commit (the Explanation Test).

| Date | Who | Tool | What the AI did | What I did | Where |
|------|-----|------|-----------------|------------|-------|
| 2026-12-06 | Kanad | Claude Code (Claude Opus 5.5) | Drafted the Phase 0 documentation and conventions: dataset and folder layout notes, Python 3.12 and GPU setup, phase and owner tables, pull request template, `.python-version` | Reviewed every diff, chose what to keep, committed and pushed each change myself | PR #3 |
| 2026-12-06 | Kanad | Claude Code (Claude Opus 5.5) | Set up the Python 3.12 environment, ran the tests, and pinned the tested library versions in `requirements.txt` | Checked the test run and the pinned versions | PR #3 |
| 2026-12-06 | Kanad | Claude Code (Claude Opus 5.5) | Proposed how to resolve the merge conflicts with Harsh's Phase 0 pipeline (his docs kept for `data/` and `eval/`) | Ran the merge, reviewed the result, committed it | PR #3 |
| 2026-12-06 | Kanad | Claude Code (Claude Opus 5.5) | Wrote `approach3_linking/labels.py` (tables and columns used by a gold SQL query, via sqlglot) and its 16 tests | Reviewed the code and test cases, ran pytest, committed | PR #4 |
| 2026-12-07 | Kanad | Claude Code (Claude Opus 5.5) | Created this log and drafted the weekly progress report text | Edited and submitted the report myself | `report/ai_usage_log.md` |
| 2026-12-07 | Kanad | Claude Code (Claude Opus 5.5) | Downloaded Spider and AmbiQT, built the shared JSONL files, ran the gold-SQL check (100% on Spider dev and val), and computed linking label statistics | Checked the counts against `data/README.md` | local only (data is git-ignored) |
| 2026-12-07 | Kanad | Claude Code (Claude Opus 5.5) | Designed and wrote the ambiguity check (`shared/ambiguity.py`: schema and candidate detectors), its AmbiQT evaluation (`shared/eval_ambiguity.py`), 23 tests, and the README section; prototyped three scoring variants | Reviewed the design, results, and tests; chose the variant | `shared/` |
