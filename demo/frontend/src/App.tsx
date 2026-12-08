import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Info } from "lucide-react";
import { api, ApiError } from "./api";
import type {
  DatasetId,
  DatasetInfo,
  ExampleQuestion,
  Health,
  HistoryEntry,
  ModelInfo,
  QueryRequest,
  ResultState,
  SchemaInfo,
} from "./types";
import { useElapsed, useMinWidth, usePersistentState, useTheme } from "./hooks";
import { Header } from "./components/Header";
import { Sidebar, type SchemaHighlights } from "./components/Sidebar";
import { QuestionInput } from "./components/QuestionInput";
import {
  ClarifyCard,
  EmptyState,
  ErrorState,
  FailedNotice,
  LoadingState,
  ResultsCard,
  SqlCard,
} from "./components/Results";
import { HistoryPanel } from "./components/HistoryPanel";
import { Drawer } from "./components/Drawer";
import { Spinner } from "./components/ui";

interface ErrorInfo {
  message: string;
  code: string;
}

function toError(err: unknown): ErrorInfo {
  if (err instanceof ApiError) return { message: err.message, code: err.code };
  return { message: "Something unexpected happened in the browser. Please try again.", code: "client_error" };
}

const HISTORY_LIMIT = 50;

export default function App() {
  const theme = useTheme();
  const wide = useMinWidth(1024);

  // -- server data ------------------------------------------------------------
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [bootError, setBootError] = useState<ErrorInfo | null>(null);
  const [booting, setBooting] = useState(true);

  // -- selections (remembered across reloads) ---------------------------------
  const [dataset, setDataset] = usePersistentState<DatasetId>("t2s.dataset", "spider");
  const [dbByDataset, setDbByDataset] = usePersistentState<Record<string, string>>("t2s.db", {});
  const [modelId, setModelId] = usePersistentState<string | null>("t2s.model", null);
  const [checkAmbiguity, setCheckAmbiguity] = usePersistentState("t2s.ambiguity", true);
  const dbId = dbByDataset[dataset] ?? null;

  // -- schema and examples ----------------------------------------------------
  const [schema, setSchema] = useState<SchemaInfo | null>(null);
  const [schemaLoading, setSchemaLoading] = useState(false);
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [examples, setExamples] = useState<ExampleQuestion[] | null>(null);
  const [examplesLoading, setExamplesLoading] = useState(false);
  const schemaCache = useRef(new Map<string, SchemaInfo>());
  const examplesCache = useRef(new Map<string, ExampleQuestion[]>());

  // -- question and result ----------------------------------------------------
  const [question, setQuestion] = useState("");
  const [evidence, setEvidence] = useState("");
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<QueryRequest | null>(null);
  const [result, setResult] = useState<ResultState | null>(null);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [queryError, setQueryError] = useState<ErrorInfo | null>(null);
  const [lastRequest, setLastRequest] = useState<QueryRequest | null>(null);
  const [history, setHistory] = usePersistentState<HistoryEntry[]>("t2s.history", [], "session");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const elapsed = useElapsed(busy);
  const questionRef = useRef<HTMLTextAreaElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // -- boot -------------------------------------------------------------------
  const boot = useCallback(async () => {
    setBooting(true);
    setBootError(null);
    try {
      const [h, m, d] = await Promise.all([api.health(), api.models(), api.databases()]);
      setHealth(h);
      setModels(m.models);
      setDatasets(d.datasets);
      setModelId((current) => {
        const ok = (id: string | null) =>
          !!id && m.models.some((x) => x.id === id && (x.status === "ready" || x.status === "available"));
        return ok(current) ? current : m.default_model;
      });
      // A dataset and database to start with.
      const available = d.datasets.map((x) => x.id);
      setDataset((current) => (available.includes(current) ? current : (available[0] ?? "spider")));
      setDbByDataset((current) => {
        const next = { ...current };
        for (const ds of d.datasets) {
          if (!ds.databases.some((db) => db.db_id === next[ds.id])) {
            const preferred = ds.id === "spider" ? "concert_singer" : "california_schools";
            next[ds.id] = ds.databases.find((db) => db.db_id === preferred)?.db_id ?? ds.databases[0]?.db_id;
          }
        }
        return next;
      });
    } catch (err) {
      setBootError(toError(err));
    } finally {
      setBooting(false);
    }
  }, [setModelId, setDataset, setDbByDataset]);

  useEffect(() => {
    void boot();
  }, [boot]);

  // Deep links, e.g. ?dataset=spider&db=concert_singer&q=How+many+singers+do+we+have%3F&run=1
  // (handy for a prepared demo). Read once, after the first successful boot.
  const deepLink = useRef<{ q: string; run: boolean } | null>(null);
  const deepLinkRead = useRef(false);
  useEffect(() => {
    if (booting || bootError || deepLinkRead.current) return;
    deepLinkRead.current = true;
    const params = new URLSearchParams(window.location.search);
    const ds = params.get("dataset") as DatasetId | null;
    const db = params.get("db");
    const model = params.get("model");
    if (ds && datasets.some((d) => d.id === ds)) setDataset(ds);
    const target = datasets.find((d) => d.id === (ds ?? dataset));
    if (db && target?.databases.some((x) => x.db_id === db)) setDbByDataset((m) => ({ ...m, [target.id]: db }));
    if (model && models.some((m) => m.id === model)) setModelId(model);
    const q = params.get("q");
    if (q) {
      setQuestion(q);
      setEvidence(params.get("evidence") ?? "");
      deepLink.current = { q, run: params.get("run") === "1" };
    }
    if ([...params.keys()].length) window.history.replaceState(null, "", window.location.pathname);
  }, [booting, bootError, datasets, models, dataset, setDataset, setDbByDataset, setModelId]);

  const refreshModels = useCallback(() => {
    api.models().then((m) => setModels(m.models)).catch(() => {});
  }, []);

  // -- load schema + examples of the selected database ------------------------
  useEffect(() => {
    if (!dbId || booting || bootError) return;
    const key = `${dataset}/${dbId}`;
    let cancelled = false;

    const cachedSchema = schemaCache.current.get(key);
    setSchemaError(null);
    if (cachedSchema) {
      setSchema(cachedSchema);
      setSchemaLoading(false);
    } else {
      setSchema(null);
      setSchemaLoading(true);
      api
        .schema(dataset, dbId)
        .then((s) => {
          schemaCache.current.set(key, s);
          if (!cancelled) setSchema(s);
        })
        .catch((err) => !cancelled && setSchemaError(toError(err).message))
        .finally(() => !cancelled && setSchemaLoading(false));
    }

    const cachedExamples = examplesCache.current.get(key);
    if (cachedExamples) {
      setExamples(cachedExamples);
      setExamplesLoading(false);
    } else {
      setExamples(null);
      setExamplesLoading(true);
      api
        .examples(dataset, dbId)
        .then((e) => {
          examplesCache.current.set(key, e.examples);
          if (!cancelled) setExamples(e.examples);
        })
        .catch(() => !cancelled && setExamples([]))
        .finally(() => !cancelled && setExamplesLoading(false));
    }
    return () => {
      cancelled = true;
    };
  }, [dataset, dbId, booting, bootError]);

  // -- "/" focuses the question ----------------------------------------------
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      const typing = target.closest("input, textarea, select, [contenteditable=true]");
      if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        questionRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  // -- selections -------------------------------------------------------------
  const clearResult = () => {
    abortRef.current?.abort();
    setResult(null);
    setCurrentId(null);
    setQueryError(null);
  };

  const changeDataset = (d: DatasetId) => {
    if (d === dataset) return;
    setDataset(d);
    setEvidence("");
    clearResult();
  };

  const changeDb = (db: string) => {
    if (db !== dbId) {
      setDbByDataset((m) => ({ ...m, [dataset]: db }));
      clearResult();
    }
    setSidebarOpen(false);
    requestAnimationFrame(() => questionRef.current?.focus());
  };

  // -- asking -----------------------------------------------------------------
  const model = models.find((m) => m.id === modelId) ?? null;
  const ambiguityAvailable = health?.features.ambiguity_check ?? false;
  const numCandidates = health?.features.num_candidates ?? 4;

  const disabledReason = !dbId
    ? "Pick a database first."
    : !model
      ? "No model is available. Check demo/config.yaml."
      : model.status === "unavailable"
        ? `${model.name} can't be used: ${model.reason ?? "unavailable"}.`
        : null;

  const send = async (request: QueryRequest) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    setPending(request);
    setQueryError(null);
    setLastRequest(request);
    try {
      const response = await api.query(request, controller.signal);
      const state: ResultState = { response, edited: null };
      const entry: HistoryEntry = { id: crypto.randomUUID?.() ?? String(Date.now()), at: Date.now(), request, result: state };
      setResult(state);
      setCurrentId(entry.id);
      setHistory((h) => [entry, ...h].slice(0, HISTORY_LIMIT));
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setResult(null);
      setQueryError(toError(err));
    } finally {
      if (abortRef.current === controller) {
        setBusy(false);
        setPending(null);
        refreshModels();
      }
    }
  };

  const submit = () => {
    if (!dbId || !modelId || !question.trim() || disabledReason) return;
    void send({
      question: question.trim(),
      dataset,
      db_id: dbId,
      evidence: dataset === "bird" && evidence.trim() ? evidence.trim() : null,
      model_id: modelId,
      check_ambiguity: ambiguityAvailable && checkAmbiguity,
      clarification: null,
    });
  };

  // Run a deep-linked question once the database and model are set.
  useEffect(() => {
    const link = deepLink.current;
    if (!link || !dbId || !modelId || question !== link.q) return;
    deepLink.current = null;
    if (link.run && !disabledReason) submit();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dbId, modelId, question, disabledReason]);

  const answerClarification = (clarification: string) => {
    if (result?.response.status !== "clarify") return;
    const r = result.response;
    void send({
      question: r.question,
      dataset: r.dataset,
      db_id: r.db_id,
      evidence: r.evidence,
      model_id: r.model_id,
      check_ambiguity: false,
      clarification,
    });
  };

  const skipClarification = () => {
    if (result?.response.status !== "clarify") return;
    const r = result.response;
    void send({
      question: r.question,
      dataset: r.dataset,
      db_id: r.db_id,
      evidence: r.evidence,
      model_id: r.model_id,
      check_ambiguity: false,
      clarification: null,
    });
  };

  const updateCurrent = (next: ResultState) => {
    setResult(next);
    if (currentId) setHistory((h) => h.map((e) => (e.id === currentId ? { ...e, result: next } : e)));
  };

  const runEdited = async (sql: string): Promise<string | null> => {
    if (!result || result.response.status === "clarify") return "Nothing to run.";
    const r = result.response;
    try {
      const edited = await api.execute({ sql, dataset: r.dataset, db_id: r.db_id });
      updateCurrent({ ...result, edited });
      return null;
    } catch (err) {
      return toError(err).message;
    }
  };

  const restore = (entry: HistoryEntry) => {
    abortRef.current?.abort();
    setBusy(false);
    setDataset(entry.request.dataset);
    setDbByDataset((m) => ({ ...m, [entry.request.dataset]: entry.request.db_id }));
    if (models.some((m) => m.id === entry.request.model_id)) setModelId(entry.request.model_id);
    setQuestion(entry.request.question);
    setEvidence(entry.request.evidence ?? "");
    setResult(entry.result);
    setCurrentId(entry.id);
    setQueryError(null);
  };

  // -- schema highlights from the current result ------------------------------
  const highlights: SchemaHighlights | null = useMemo(() => {
    if (!result || result.response.status === "clarify") return null;
    const r = result.response;
    if (r.dataset !== dataset || r.db_id !== dbId) return null;
    const source = result.edited ?? r;
    return { tablesUsed: source.tables_used, columnsUsed: source.columns_used, retrievedTables: r.retrieved_tables };
  }, [result, dataset, dbId]);

  // -- render -----------------------------------------------------------------
  const datasetInfo = datasets.find((d) => d.id === dataset);
  const dbInfo = datasetInfo?.databases.find((d) => d.db_id === dbId);
  const modelDatasetNote =
    model && model.trained_on.length > 0 && !model.trained_on.includes(dataset)
      ? `${model.name} was trained on ${model.trained_on.map((d) => (d === "bird" ? "BIRD" : "Spider")).join(" + ")} only, so expect weaker results on ${dataset === "bird" ? "BIRD" : "Spider"}.`
      : null;

  const sidebar = (
    <Sidebar
      datasets={datasets}
      dataset={dataset}
      onDatasetChange={changeDataset}
      dbId={dbId}
      onDbChange={changeDb}
      schema={schema}
      schemaLoading={schemaLoading}
      schemaError={schemaError}
      highlights={highlights}
      onClose={wide ? undefined : () => setSidebarOpen(false)}
    />
  );

  const response = result?.response;

  return (
    <div className="min-h-screen bg-bg text-fg">
      <a
        href="#question"
        className="sr-only z-50 rounded-lg bg-primary px-3 py-2 text-primary-fg focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to question
      </a>
      <Header
        models={models}
        modelId={modelId}
        onModelChange={setModelId}
        dark={theme.dark}
        onToggleTheme={theme.toggle}
        onOpenSidebar={() => setSidebarOpen(true)}
        showSidebarButton={!wide}
        historyCount={history.length}
        onOpenHistory={() => setHistoryOpen(true)}
        ambiguityAvailable={ambiguityAvailable}
        checkAmbiguity={checkAmbiguity}
        setCheckAmbiguity={setCheckAmbiguity}
        numCandidates={numCandidates}
      />

      <div className="flex">
        {wide && (
          <aside
            aria-label="Databases and schema"
            className="sticky top-16 h-[calc(100vh-4rem)] w-[320px] shrink-0 border-r border-line bg-surface/40 2xl:w-[360px]"
          >
            {!booting && !bootError && sidebar}
            {booting && (
              <div className="space-y-3 p-4">
                <div className="skeleton h-12 w-full rounded-xl" />
                <div className="skeleton h-9 w-full" />
                {[0, 1, 2, 3, 4].map((i) => (
                  <div key={i} className="skeleton h-7 w-full" />
                ))}
              </div>
            )}
          </aside>
        )}
        {!wide && (
          <Drawer open={sidebarOpen} onClose={() => setSidebarOpen(false)} side="left" label="Databases and schema">
            {sidebar}
          </Drawer>
        )}

        <main className="min-w-0 flex-1 px-4 py-6 sm:px-8 sm:py-8 2xl:px-12">
          <div className="mx-auto max-w-[1120px] space-y-6">
            {booting && (
              <div className="flex items-center gap-3 py-20 text-muted" aria-live="polite">
                <Spinner className="h-5 w-5 text-primary" /> Connecting to the demo server…
              </div>
            )}
            {bootError && !booting && <ErrorState message={bootError.message} code={bootError.code} onRetry={boot} />}

            {!booting && !bootError && (
              <>
                <div className="flex flex-wrap items-end justify-between gap-3">
                  <div className="min-w-0">
                    <nav aria-label="Selected database" className="flex items-center gap-1.5 text-[13px] text-muted">
                      <span>{datasetInfo?.name ?? dataset}</span>
                      <ChevronRight className="h-3.5 w-3.5 text-subtle" aria-hidden />
                      <span>{datasetInfo?.split ?? "dev"}</span>
                    </nav>
                    <h1 className="mt-0.5 truncate text-2xl font-semibold tracking-tight sm:text-[28px]">
                      {dbId ? dbId.replace(/_/g, " ") : "No database selected"}
                    </h1>
                  </div>
                  {dbInfo && (
                    <p className="text-[13px] text-subtle">
                      {dbInfo.table_count} tables · {dbInfo.question_count} dev questions
                    </p>
                  )}
                </div>

                <QuestionInput
                  ref={questionRef}
                  question={question}
                  setQuestion={setQuestion}
                  evidence={evidence}
                  setEvidence={setEvidence}
                  dataset={dataset}
                  dbId={dbId}
                  examples={examples}
                  examplesLoading={examplesLoading}
                  busy={busy}
                  disabledReason={disabledReason}
                  onSubmit={submit}
                />

                {modelDatasetNote && (
                  <p className="flex items-center gap-2 text-[13px] text-muted">
                    <Info className="h-4 w-4 shrink-0 text-amber" aria-hidden /> {modelDatasetNote}
                  </p>
                )}

                <div className="h-px bg-line" />

                <div className="space-y-4" aria-live="polite">
                  {busy && pending && (
                    <LoadingState
                      elapsed={elapsed}
                      modelName={models.find((m) => m.id === pending.model_id)?.name ?? "The model"}
                      modelLoaded={
                        models.find((m) => m.id === pending.model_id)?.loaded_datasets.includes(pending.dataset) ?? false
                      }
                      checkAmbiguity={pending.check_ambiguity && !pending.clarification}
                      numCandidates={numCandidates}
                    />
                  )}

                  {!busy && queryError && (
                    <ErrorState
                      message={queryError.message}
                      code={queryError.code}
                      onRetry={lastRequest ? () => void send(lastRequest) : undefined}
                    />
                  )}

                  {!busy && !queryError && !response && <EmptyState dbId={dbId} />}

                  {!busy && response?.status === "clarify" && (
                    <ClarifyCard response={response} onAnswer={answerClarification} onSkip={skipClarification} />
                  )}

                  {!busy && response && response.status !== "clarify" && (
                    <div className="animate-fade-in space-y-4">
                      {response.status === "failed" && !result?.edited && <FailedNotice count={response.attempts.length} />}
                      <SqlCard
                        response={response}
                        edited={result?.edited ?? null}
                        onRunEdited={runEdited}
                        onRevert={() => result && updateCurrent({ ...result, edited: null })}
                      />
                      {(response.status === "ok" || result?.edited) && (
                        <ResultsCard payload={result?.edited ?? response} />
                      )}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </main>
      </div>

      <HistoryPanel
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        entries={history}
        models={models}
        currentId={currentId}
        onRestore={restore}
        onClear={() => setHistory([])}
      />
    </div>
  );
}
