import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  CircleDashed,
  CircleX,
  Clock,
  Copy,
  Cpu,
  Download,
  HelpCircle,
  Layers,
  MessageCircleQuestion,
  Pencil,
  Play,
  RotateCcw,
  Rows3,
  Undo2,
  WifiOff,
} from "lucide-react";
import type { Attempt, Cell, ClarifyResponse, ExecuteResponse, RowsPayload, SqlResponse } from "../types";
import { cx, formatCount, formatMs, plural, toCsv } from "../utils/format";
import { formatSql } from "../utils/sql";
import { HighlightedSql, SqlEditor } from "./SqlCode";
import { Badge, Button, Card, Spinner } from "./ui";

// ---------------------------------------------------------------------------
// SQL card
// ---------------------------------------------------------------------------

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const id = window.setTimeout(() => setCopied(false), 1600);
    return () => window.clearTimeout(id);
  }, [copied]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Clipboard API needs a secure context; fall back to a hidden textarea.
      const el = document.createElement("textarea");
      el.value = text;
      document.body.appendChild(el);
      el.select();
      document.execCommand("copy");
      el.remove();
    }
    setCopied(true);
  };
  return (
    <Button size="sm" variant="ghost" onClick={copy} aria-live="polite">
      {copied ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
      {copied ? "Copied" : "Copy"}
    </Button>
  );
}

export function SqlCard({
  response,
  edited,
  onRunEdited,
  onRevert,
}: {
  response: SqlResponse;
  edited: ExecuteResponse | null;
  onRunEdited: (sql: string) => Promise<string | null>;
  onRevert: () => void;
}) {
  const modelSql = useMemo(() => formatSql(response.sql), [response.sql]);
  const shownSql = edited ? edited.sql : modelSql;
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(shownSql);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  useEffect(() => {
    setEditing(false);
    setRunError(null);
  }, [response]);

  const startEdit = () => {
    setDraft(shownSql);
    setRunError(null);
    setEditing(true);
  };
  const run = async () => {
    if (!draft.trim() || running) return;
    setRunning(true);
    setRunError(null);
    const error = await onRunEdited(draft);
    setRunning(false);
    if (error) setRunError(error);
    else setEditing(false);
  };

  const n = response.attempts.length;
  const fallback = response.status === "ok" && (response.chosen_index ?? 0) > 0;
  const failed = response.status === "failed";

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-5 py-3">
        <h2 className="text-sm font-semibold">{edited ? "Your SQL" : "Generated SQL"}</h2>
        <div className="flex flex-wrap items-center gap-1.5">
          {!edited && (
            <Badge tone="neutral" icon={<Cpu className="h-3 w-3" />} title="Time the model took to generate all candidates">
              Model {formatMs(response.model_latency_ms)}
            </Badge>
          )}
          {!edited && response.status === "ok" && n > 1 && (
            <Badge tone={fallback ? "amber" : "success"} icon={<Layers className="h-3 w-3" />}>
              Candidate {(response.chosen_index ?? 0) + 1} of {n}
            </Badge>
          )}
          {!edited && failed && (
            <Badge tone="danger" icon={<CircleX className="h-3 w-3" />}>
              Didn't run
            </Badge>
          )}
          {edited && <Badge tone="primary" icon={<Pencil className="h-3 w-3" />}>Edited</Badge>}
          {response.clarification && !edited && (
            <Badge tone="amber" icon={<MessageCircleQuestion className="h-3 w-3" />} title="Your answer to the clarifying question">
              {response.clarification}
            </Badge>
          )}
        </div>
        <div className="ml-auto flex items-center gap-1">
          {!editing && <CopyButton text={shownSql} />}
          {!editing && (
            <Button size="sm" variant="ghost" onClick={startEdit}>
              <Pencil className="h-3.5 w-3.5" /> Edit and run
            </Button>
          )}
          {editing && (
            <>
              <Button size="sm" variant="ghost" onClick={() => setEditing(false)} disabled={running}>
                Cancel
              </Button>
              <Button size="sm" variant="primary" onClick={run} disabled={running || !draft.trim()}>
                {running ? <Spinner className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />} Run
              </Button>
            </>
          )}
        </div>
      </div>

      <div className={cx("bg-code px-5 py-4 transition-colors", editing && "ring-2 ring-primary/30 ring-inset")}>
        {editing ? (
          <SqlEditor value={draft} onChange={setDraft} onSubmit={run} label="Edit the SQL" autoFocus />
        ) : (
          <pre className="m-0 overflow-x-auto">
            <HighlightedSql sql={shownSql} />
          </pre>
        )}
      </div>

      {editing && (
        <div className="flex items-center gap-2 border-t border-line px-5 py-2 text-xs text-subtle">
          Only a single SELECT (or WITH … SELECT) runs, read-only. <span className="ml-auto">Ctrl+Enter to run</span>
        </div>
      )}
      {runError && (
        <div className="flex items-start gap-2 border-t border-line bg-danger-soft px-5 py-2.5 text-[13px] text-danger" role="alert">
          <CircleX className="mt-0.5 h-4 w-4 shrink-0" />
          <span className="font-mono break-words">{runError}</span>
        </div>
      )}
      {edited && !editing && (
        <div className="flex items-center gap-2 border-t border-line px-5 py-2 text-[13px] text-muted">
          Showing results for your edited SQL.
          <Button size="sm" variant="ghost" className="ml-auto" onClick={onRevert}>
            <Undo2 className="h-3.5 w-3.5" /> Back to model SQL
          </Button>
        </div>
      )}

      {!edited && n > 1 && <AttemptsTimeline attempts={response.attempts} defaultOpen={fallback || failed} chosen={response.chosen_index} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Attempts timeline (execution-guided fallback)
// ---------------------------------------------------------------------------

function AttemptsTimeline({ attempts, defaultOpen, chosen }: { attempts: Attempt[]; defaultOpen: boolean; chosen: number | null }) {
  const [open, setOpen] = useState(defaultOpen);
  useEffect(() => setOpen(defaultOpen), [attempts, defaultOpen]);
  const failedBefore = chosen === null ? attempts.filter((a) => a.status === "error").length : chosen;
  const summary =
    chosen === null
      ? `None of the ${attempts.length} candidates ran`
      : chosen === 0
        ? `The top candidate ran on the first try`
        : `${plural(failedBefore, "candidate")} failed, so candidate ${chosen + 1} was used`;

  return (
    <div className="border-t border-line">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-5 py-2.5 text-left text-[13px] text-muted transition-colors hover:bg-surface-2/60 hover:text-fg"
      >
        <Layers className="h-4 w-4 text-subtle" />
        <span className="font-medium">Execution-guided fallback</span>
        <span className="text-subtle">· {summary}</span>
        <ChevronDown className={cx("ml-auto h-4 w-4 transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <ol className="relative animate-fade-in px-5 pt-1 pb-4">
          {attempts.map((a, i) => (
            <li key={a.index} className="relative flex gap-3 pb-3 last:pb-0">
              {i < attempts.length - 1 && <span className="absolute top-6 bottom-0 left-[9px] w-px bg-line" aria-hidden />}
              <span className="relative z-10 mt-0.5 shrink-0 bg-surface">
                {a.status === "ok" && <CircleCheck className="h-[19px] w-[19px] text-success" aria-label="ran" />}
                {a.status === "error" && <CircleX className="h-[19px] w-[19px] text-danger" aria-label="failed" />}
                {a.status === "skipped" && <CircleDashed className="h-[19px] w-[19px] text-subtle" aria-label="not needed" />}
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-semibold text-fg">Candidate {a.index + 1}</span>
                  {a.status === "ok" && <Badge tone="success">Ran · {formatMs(a.execution_ms)}</Badge>}
                  {a.status === "error" && <Badge tone="danger">Error</Badge>}
                  {a.status === "skipped" && <span className="text-subtle">not needed</span>}
                </div>
                <div className={cx("mt-1 rounded-lg border border-line bg-code px-3 py-2", a.status === "skipped" && "opacity-60")}>
                  <HighlightedSql sql={a.sql} className="!text-[12.5px] !leading-5" />
                </div>
                {a.error && <p className="mt-1 font-mono text-xs break-words text-danger">{a.error}</p>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Results table
// ---------------------------------------------------------------------------

const PAGE_SIZES = [25, 50, 100];

function CellValue({ value }: { value: Cell }) {
  if (value === null) return <span className="text-subtle italic">NULL</span>;
  if (typeof value === "number") return <span className="tabular-nums">{Number.isInteger(value) ? value : +value.toFixed(6)}</span>;
  return <>{String(value)}</>;
}

function isNumericColumn(rows: Cell[][], index: number) {
  let seen = 0;
  for (const row of rows.slice(0, 50)) {
    const v = row[index];
    if (v === null) continue;
    if (typeof v !== "number") return false;
    seen++;
  }
  return seen > 0;
}

export function ResultsCard({ payload, title = "Results" }: { payload: RowsPayload; title?: string }) {
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(25);
  useEffect(() => setPage(0), [payload, pageSize]);

  const { columns, rows } = payload;
  const pages = Math.max(1, Math.ceil(rows.length / pageSize));
  const visible = rows.slice(page * pageSize, (page + 1) * pageSize);
  const numeric = useMemo(() => columns.map((_, i) => isNumericColumn(rows, i)), [columns, rows]);
  const single = rows.length === 1 && columns.length === 1;
  const total = payload.total_exact ? formatCount(payload.total_rows) : `${formatCount(payload.total_rows)}+`;

  const download = () => {
    const blob = new Blob([toCsv(columns, rows)], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "results.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-5 py-3">
        <h2 className="text-sm font-semibold">{title}</h2>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone="neutral" icon={<Rows3 className="h-3 w-3" />}>
            {payload.total_rows === 1 && payload.total_exact ? "1 row" : `${total} rows`}
          </Badge>
          <Badge tone="neutral" icon={<Clock className="h-3 w-3" />} title="Time SQLite took to run the query">
            Executed in {formatMs(payload.execution_ms)}
          </Badge>
          {payload.truncated && (
            <Badge tone="amber" title="Only the first rows are sent to the browser">
              Showing first {formatCount(rows.length)}
            </Badge>
          )}
        </div>
        {rows.length > 0 && (
          <Button size="sm" variant="ghost" className="ml-auto" onClick={download}>
            <Download className="h-3.5 w-3.5" /> CSV
          </Button>
        )}
      </div>

      {single && (
        <div className="border-b border-line bg-surface-2/40 px-5 py-5">
          <div className="text-xs font-medium text-subtle">{columns[0]}</div>
          <div className="mt-1 text-4xl font-semibold tracking-tight text-fg tabular-nums">
            <CellValue value={rows[0][0]} />
          </div>
        </div>
      )}

      {rows.length === 0 ? (
        <div className="flex flex-col items-center px-5 py-10 text-center">
          <div className="flex h-10 w-10 items-center justify-center rounded-full bg-surface-2">
            <Rows3 className="h-5 w-5 text-subtle" />
          </div>
          <p className="mt-3 text-sm font-medium">The query ran but returned no rows.</p>
          {columns.length > 0 && <p className="mt-1 text-[13px] text-subtle">Columns: {columns.join(", ")}</p>}
        </div>
      ) : (
        <div className="max-h-[min(560px,60vh)] overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-[13.5px]">
            <thead>
              <tr>
                <th className="sticky top-0 left-0 z-20 w-12 border-b border-line bg-surface-2 px-3 py-2 text-right text-[11px] font-medium text-subtle">
                  #
                </th>
                {columns.map((c, i) => (
                  <th
                    key={i}
                    scope="col"
                    className={cx(
                      "sticky top-0 z-10 border-b border-line bg-surface-2 px-4 py-2 font-mono text-[12px] font-semibold whitespace-nowrap text-muted",
                      numeric[i] ? "text-right" : "text-left",
                    )}
                  >
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((row, r) => (
                <tr key={r} className="group">
                  <td className="sticky left-0 border-b border-line bg-surface px-3 py-2 text-right text-[11.5px] text-subtle tabular-nums group-hover:bg-surface-2">
                    {page * pageSize + r + 1}
                  </td>
                  {row.map((cell, i) => (
                    <td
                      key={i}
                      title={cell === null ? undefined : String(cell)}
                      className={cx(
                        "max-w-[28rem] truncate border-b border-line px-4 py-2 group-hover:bg-surface-2/70",
                        numeric[i] && "text-right",
                      )}
                    >
                      <CellValue value={cell} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {rows.length > PAGE_SIZES[0] && (
        <div className="flex flex-wrap items-center gap-3 border-t border-line px-5 py-2.5 text-[13px] text-muted">
          <span className="tabular-nums">
            {formatCount(page * pageSize + 1)}–{formatCount(Math.min((page + 1) * pageSize, rows.length))} of {formatCount(rows.length)}
            {payload.truncated && <span className="text-subtle"> shown ({total} total)</span>}
          </span>
          <label className="ml-auto flex items-center gap-2">
            <span className="text-subtle">Rows per page</span>
            <select
              value={pageSize}
              onChange={(e) => setPageSize(Number(e.target.value))}
              className="h-8 rounded-lg border border-line bg-surface px-2 text-[13px] text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              {PAGE_SIZES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <div className="flex items-center gap-1">
            <Button size="sm" variant="ghost" aria-label="Previous page" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
              <ChevronLeft className="h-4 w-4" />
            </Button>
            <span className="min-w-[64px] text-center tabular-nums">
              {page + 1} / {pages}
            </span>
            <Button size="sm" variant="ghost" aria-label="Next page" disabled={page >= pages - 1} onClick={() => setPage((p) => p + 1)}>
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        </div>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Failed (no candidate ran)
// ---------------------------------------------------------------------------

export function FailedNotice({ count }: { count: number }) {
  return (
    <div className="flex items-start gap-3 rounded-2xl border border-danger/25 bg-danger-soft px-5 py-4" role="alert">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-danger" />
      <div className="text-sm">
        <p className="font-semibold text-danger">None of the {plural(count, "generated query", "generated queries")} ran on this database.</p>
        <p className="mt-0.5 text-muted">
          Try rephrasing the question with the table or column names from the schema, or fix the SQL with “Edit and run”.
        </p>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Clarifying question
// ---------------------------------------------------------------------------

export function ClarifyCard({
  response,
  onAnswer,
  onSkip,
}: {
  response: ClarifyResponse;
  onAnswer: (clarification: string) => void;
  onSkip: () => void;
}) {
  const [text, setText] = useState("");
  const request = response.clarification_request;
  return (
    <Card className="animate-fade-in overflow-hidden border-amber/40">
      <div className="flex items-start gap-3 bg-amber-soft px-5 py-4">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-surface text-amber shadow-card">
          <HelpCircle className="h-5 w-5" />
        </span>
        <div className="min-w-0">
          <p className="text-[11.5px] font-semibold tracking-wide text-amber-ink uppercase">Clarifying question</p>
          <p className="mt-0.5 text-lg leading-7 font-semibold text-fg">{request.question}</p>
          <p className="mt-1 text-[13px] text-muted">
            Your question matches more than one part of the schema about equally well, so the system asks before writing SQL.
          </p>
        </div>
      </div>
      <div className="space-y-4 px-5 py-4">
        <div className="flex flex-wrap gap-2">
          {request.options.map((o) => (
            <Button key={o.item} variant="secondary" size="lg" onClick={() => onAnswer(o.value)} className="font-mono !text-sm">
              {o.label}
            </Button>
          ))}
          <Button variant="ghost" size="lg" onClick={onSkip}>
            Answer as written
          </Button>
        </div>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (text.trim()) onAnswer(text.trim());
          }}
        >
          <label htmlFor="clarify-text" className="sr-only">
            Or type your answer
          </label>
          <input
            id="clarify-text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={300}
            placeholder={`Or type your answer, e.g. “${request.options[request.options.length - 1]?.value ?? "use the singer table"}”`}
            className="h-10 min-w-0 flex-1 rounded-lg border border-line-strong bg-surface px-3 text-sm placeholder:text-subtle focus:border-primary/60 focus:ring-4 focus:ring-primary/10 focus:outline-none"
          />
          <Button type="submit" variant="primary" disabled={!text.trim()}>
            Continue
          </Button>
        </form>
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Loading, empty, and error states
// ---------------------------------------------------------------------------

export function LoadingState({
  elapsed,
  modelName,
  modelLoaded,
  checkAmbiguity,
  numCandidates,
}: {
  elapsed: number;
  modelName: string;
  modelLoaded: boolean;
  checkAmbiguity: boolean;
  numCandidates: number;
}) {
  const steps = [
    ...(checkAmbiguity ? ["Ambiguity check"] : []),
    ...(!modelLoaded ? ["Load model"] : []),
    `Generate ${numCandidates} candidates`,
    "Run on the database",
  ];
  return (
    <div className="space-y-4" aria-live="polite" aria-busy="true">
      <Card className="overflow-hidden">
        <div className="relative h-1 overflow-hidden bg-surface-2">
          <div className="absolute inset-y-0 w-2/5 animate-progress rounded-full bg-gradient-to-r from-transparent via-primary to-transparent" />
        </div>
        <div className="flex flex-wrap items-center gap-3 px-5 py-4">
          <Spinner className="h-5 w-5 text-primary" />
          <div className="min-w-0">
            <p className="text-sm font-semibold">
              {!modelLoaded && elapsed > 600 ? `Loading ${modelName} into memory…` : `${modelName} is writing SQL…`}
            </p>
            <p className="text-[13px] text-muted">
              {!modelLoaded
                ? "The first question loads the model, which takes a little longer. Later questions are fast."
                : "Beam search, then each candidate is run until one works."}
            </p>
          </div>
          <span className="ml-auto font-mono text-sm text-subtle tabular-nums">{(elapsed / 1000).toFixed(1)} s</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 border-t border-line px-5 py-2.5 text-xs text-muted">
          {steps.map((s, i) => (
            <span key={s} className="inline-flex items-center gap-1.5">
              {i > 0 && <ChevronRight className="h-3 w-3 text-subtle" />}
              {s}
            </span>
          ))}
        </div>
      </Card>
      <Card className="p-5">
        <div className="skeleton h-4 w-40" />
        <div className="mt-4 space-y-2.5">
          <div className="skeleton h-3.5 w-[72%]" />
          <div className="skeleton h-3.5 w-[48%]" />
          <div className="skeleton h-3.5 w-[60%]" />
        </div>
      </Card>
      <Card className="p-5">
        <div className="skeleton h-4 w-24" />
        <div className="mt-4 space-y-2">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="grid grid-cols-4 gap-4">
              <div className="skeleton h-3.5" />
              <div className="skeleton h-3.5" />
              <div className="skeleton h-3.5" />
              <div className="skeleton h-3.5" />
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

export function EmptyState({ dbId }: { dbId: string | null }) {
  const steps = [
    { title: "Pick a database", text: "Choose Spider or BIRD, then a database. Its schema appears on the left." },
    { title: "Ask in plain English", text: "Type a question, or start from one of the examples above." },
    { title: "Inspect the answer", text: "See the SQL, the rows it returns, and the tables it used." },
  ];
  return (
    <div className="rounded-2xl border border-dashed border-line-strong px-6 py-8">
      <p className="text-center text-sm font-medium text-muted">
        {dbId ? (
          <>
            Ready. Ask anything about <span className="font-mono text-fg">{dbId}</span>.
          </>
        ) : (
          "Pick a database to get started."
        )}
      </p>
      <ol className="mx-auto mt-6 grid max-w-3xl gap-4 sm:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s.title} className="rounded-xl bg-surface/70 p-4">
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-primary-soft text-xs font-semibold text-primary-ink">
              {i + 1}
            </span>
            <p className="mt-3 text-sm font-semibold">{s.title}</p>
            <p className="mt-1 text-[13px] leading-5 text-muted">{s.text}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function ErrorState({ message, code, onRetry }: { message: string; code: string; onRetry?: () => void }) {
  const offline = code === "network_error";
  const title =
    offline
      ? "Can't reach the server"
      : code === "model_unavailable"
        ? "This model isn't available"
        : code === "model_error"
          ? "The model ran into a problem"
          : "Something went wrong";
  return (
    <div className="flex animate-fade-in items-start gap-3 rounded-2xl border border-danger/25 bg-danger-soft px-5 py-4" role="alert">
      {offline ? <WifiOff className="mt-0.5 h-5 w-5 shrink-0 text-danger" /> : <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-danger" />}
      <div className="min-w-0 flex-1 text-sm">
        <p className="font-semibold text-danger">{title}</p>
        <p className="mt-0.5 break-words text-muted">{message}</p>
      </div>
      {onRetry && (
        <Button size="sm" variant="secondary" onClick={onRetry}>
          <RotateCcw className="h-3.5 w-3.5" /> Try again
        </Button>
      )}
    </div>
  );
}
