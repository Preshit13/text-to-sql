# demo/

**Text-to-SQL Studio** is the project's demo app. You pick a Spider or BIRD database, ask a question in plain English, and see the SQL the model wrote, the rows it returns, and which tables it used.

What it shows:

- **Generated SQL** with syntax highlighting, a copy button, and *Edit and run*: change the SQL and run it again (read-only, a single SELECT/WITH only).
- **Results**: a table with sticky headers, pagination, row counts, and CSV download. A one-value answer, such as a count, is also shown large.
- **Execution-guided fallback**: the model writes 4 beam-search candidates, and they are run in order until one works. When the first one fails, a timeline shows every attempt and its error.
- **Ambiguity check** (`shared/ambiguity.py`): when two tables or columns match the question about equally well, the app asks a clarifying question before writing SQL. You pick an option, type an answer, or choose *answer as written*.
- **Schema explorer**: tables, column types, and primary and foreign keys. The tables and columns the latest query used are highlighted. For a model with table retrieval, the tables retrieval kept are marked too, and the rest are dimmed.
- **History** of the session's questions. Click one to bring it back.
- Light and dark themes (the system setting is the default), model latency and execution time badges, and a layout that works on a laptop and on a 1920×1080 projector.

Models are called only through `common.interface.TextToSQLModel.predict`, so new approaches plug in without UI changes (see [Adding a model](#adding-a-model)).

Owner: Preshit

## Layout

```
demo/
├── config.yaml          models offered, number of candidates, execution limits, ambiguity check
├── backend/             FastAPI app
│   ├── app.py           endpoints; also serves frontend/dist at / when it exists
│   ├── registry.py      model loaders and the lazy, load-once model registry
│   ├── catalog.py       Spider/BIRD dev databases, schemas, example questions
│   ├── execution.py     SELECT-only check, execution via eval.sql_exec, row cap
│   ├── settings.py      reads config.yaml
│   └── tests/           pytest, with a fake model and a tiny SQLite database
└── frontend/            React + TypeScript + Vite + Tailwind CSS
```

API, all under `/api`. Interactive docs are at `/api/docs` while the backend runs.

| Endpoint | What it does |
|----------|--------------|
| `GET /api/health` | status, available datasets, loaded models, feature flags |
| `GET /api/models` | configured models: `ready` (loaded), `available`, `coming_soon`, or `unavailable` (files missing) |
| `POST /api/models/{id}/load?dataset=spider` | load a model ahead of the first question |
| `GET /api/databases` | Spider dev and BIRD dev databases with table counts. A dataset whose files are missing is left out. |
| `GET /api/databases/{dataset}/{db_id}/schema` | tables, typed columns, primary keys, foreign keys |
| `GET /api/databases/{dataset}/{db_id}/examples` | 6 short, varied dev questions for the chips |
| `POST /api/query` | `{question, dataset, db_id, evidence?, model_id, check_ambiguity?, clarification?}`. Returns either a clarifying question, or the SQL, every attempt, rows (at most 500, plus the total), model latency, execution time, the tables and columns used, and the tables retrieval kept. |
| `POST /api/execute` | `{sql, dataset, db_id}`: run edited SQL with the same read-only checks, timeout, and row cap |

Errors are always JSON, `{"error": {"code": ..., "message": ...}}`. Stack traces go to the backend log only.

## Setup

Python packages (from the repo root, venv active). `requirements.txt` now includes `fastapi`, `uvicorn`, and `httpx`:

```bash
pip install -r requirements.txt
```

Frontend packages (needs Node 20 or newer):

```bash
cd demo/frontend
npm install
```

You also need:

- the data from [data/README.md](../data/README.md): `data/spider/` and `data/processed/spider_dev.jsonl` for Spider; `data/bird/dev/` and `data/processed/bird_dev.jsonl` for BIRD;
- the T5 checkpoint at `outputs/t5_spider_base/best/` (from training; see [approach2_t5/README.md](../approach2_t5/README.md));
- `sentence-transformers/all-MiniLM-L6-v2` in the Hugging Face cache, for the ambiguity check. It downloads on first use if it isn't there.

Set `HF_HOME` to your cache, for example `E:\hf-cache`. Once everything is cached, set `HF_HUB_OFFLINE=1`, so the app never waits on the network during a live demo.

## Running

### Development (two terminals, hot reload)

```powershell
# Terminal 1, from the repo root: the API on http://127.0.0.1:8000
$env:HF_HOME = "E:\hf-cache"
python -m demo.backend

# Terminal 2: the frontend on http://localhost:5173 (proxies /api to port 8000)
cd demo/frontend
npm run dev
```

Open http://localhost:5173.

### Single command (what to use for the presentation)

Build the frontend once, then FastAPI serves both the app and the API:

```powershell
cd demo/frontend; npm run build; cd ../..
$env:HF_HOME = "E:\hf-cache"; $env:HF_HUB_OFFLINE = "1"
python -m demo.backend --preload t5-spider
```

Open http://127.0.0.1:8000. `--preload t5-spider` loads T5 and the sentence embedder before the server starts, so the first question is as fast as the rest. Without it, the first question takes about 20 to 30 seconds longer, and the app tells you it is loading the model. Other options: `--port 8080`, `--host 0.0.0.0` (to open it from another device), and `--preload-dataset bird`.

On an 8 GB laptop, close memory-heavy programs first (browser tabs, WSL with `wsl --shutdown`, Discord). The backend needs about 1.5 to 2 GB for T5, the embedder, and PyTorch. Run only one backend at a time: each one loads its own copy of the model.

### Tests

```bash
python -m pytest demo          # backend tests: fake model, temporary SQLite database, no network
cd demo/frontend && npm run build   # type check + production build
```

## Adding a model

Models are listed in [`config.yaml`](config.yaml). Each entry:

```yaml
- id: t5-spiderbird-retrieval          # used in API calls
  name: T5-base · Spider + BIRD        # shown in the model menu
  description: FLAN-T5-base fine-tuned on Spider and BIRD, with table retrieval.
  type: t5                             # which loader builds it
  config: configs/t5_spiderbird_retrieval.yaml
  checkpoint: outputs/t5_spiderbird_retrieval/best
  trained_on: [spider, bird]           # optional hint in the UI
  enabled: true                        # false = shown as "coming soon"
```

- **Another T5 checkpoint** (for example the Spider + BIRD model): its entry is already in `config.yaml`. Put the checkpoint at `outputs/t5_spiderbird_retrieval/best` and change `enabled: false` to `enabled: true`. Its config has retrieval on, so the schema explorer also shows which tables retrieval kept. If the checkpoint is missing, the model shows as *unavailable* with the path it looked for.
- **A different approach** (Qwen, schema linking): write a loader in [`backend/registry.py`](backend/registry.py) that returns a `LoadedModel` wrapping your `TextToSQLModel`, register it in `LOADERS` under a new `type`, and enable the entry:

  ```python
  def load_qwen(spec, dataset, context):
      from approach1_qwen.model import QwenTextToSQL
      return LoadedModel(QwenTextToSQL(spec.checkpoint_path, load_config(spec.config_path)))

  LOADERS["qwen"] = load_qwen
  ```

  The app calls only `predict(question, db_id, evidence, num_candidates=4)`, so nothing in the UI changes. A model is loaded the first time it is used and then kept in memory. If its input uses only some tables, also pass `retrieved_tables=` (a function `(question, db_id, evidence) -> [table names]`) to `LoadedModel`, and the schema explorer will show them.

Other settings in `config.yaml`: `num_candidates` (beam candidates per question), `execution.timeout_seconds`, `execution.row_cap`, and `ambiguity.enabled` / `threshold`.

## Demo script

About 3 minutes, with the T5 Spider model. Every question below gets the right answer from T5 (checked against the gold SQL on Spider dev). Across the 118 example chips of the 20 Spider dev databases, 79 match the gold result. Chips are a good source of further questions, but not all of them work.

1. **Start on `concert_singer`** (Spider). Point out the schema on the left: 4 tables, with key badges. Click the chip **"How many singers do we have?"** and press *Generate*. The answer is a single number (6), shown large. The `singer` table lights up in the schema.
2. **A subquery: "Show the stadium names without any concert."** T5 writes `SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)`. `stadium` and `concert` are highlighted. Open *Execution-guided fallback* to show the 4 beam candidates.
3. **Aggregation: "What is the average, minimum, and maximum age of all singers from France?"** Three aggregates and a filter in one query. Then click *Edit and run*, change `'France'` to `'Netherlands'`, and press Ctrl+Enter to show that the SQL can be edited and re-run.
4. **Switch database to `dog_kennels`** (8 tables) and ask **"How many dogs have not gone through any treatment?"** A larger schema, and a `NOT IN` subquery across tables.
5. **Execution-guided fallback: switch to `poker_player`** and ask **"What is the average earnings of poker players?"** The top beam candidate misspells the column (`avg(Energys)`) and fails. The app runs candidate 2, `avg(Earnings)`, which is correct, and the timeline opens to show both. Then open *History* and click the first question to show the session history.

Optional extras:

- **Another database:** on `world_1`, *"How many countries have a republic as their form of government?"* (correct, a single count).
- **Prepared links:** any question can be opened from a URL, which is handy for the presentation, e.g. `http://127.0.0.1:8000/?dataset=spider&db=poker_player&q=What%20is%20the%20average%20earnings%20of%20poker%20players%3F&run=1`. Without `run=1`, the question is filled in but not sent. `model=` and `evidence=` work too.

- **A failure, honestly shown:** on `battle_death`, *"How many ships ended up being 'Captured'?"* makes T5 invent a column (`result`). All 4 candidates fail, and the timeline shows each SQLite error. This is a good moment to show *Edit and run*: change the column to `disposition_of_ship` and the query returns 4.
- **The ambiguity check:** on `car_1`, *"How many car makers are there in each continents? List the continent name and the count."* is flagged (`Continent` is in both `continents` and `countries`), and the app asks which one you mean.
- **BIRD:** switch the dataset toggle to BIRD to show the evidence field. The current T5 model was trained on Spider only, and the app says so, so BIRD answers are weak until the Spider + BIRD model is enabled.
- **Dark mode:** the moon icon in the header. It helps on some projectors.
