import { useEffect, useState } from "react";
import { CircleCheck, CircleX, History, HelpCircle, Trash2, X } from "lucide-react";
import type { HistoryEntry, ModelInfo } from "../types";
import { cx, timeAgo } from "../utils/format";
import { Drawer } from "./Drawer";
import { Button, IconButton } from "./ui";

function StatusIcon({ entry }: { entry: HistoryEntry }) {
  const r = entry.result.response;
  if (r.status === "clarify") return <HelpCircle className="h-4 w-4 text-amber" aria-label="clarifying question" />;
  if (r.status === "failed") return <CircleX className="h-4 w-4 text-danger" aria-label="no query ran" />;
  return <CircleCheck className="h-4 w-4 text-success" aria-label="ran" />;
}

function summary(entry: HistoryEntry) {
  const r = entry.result.response;
  if (r.status === "clarify") return "Asked to clarify";
  if (r.status === "failed") return "No candidate ran";
  const rows = entry.result.edited ?? r;
  return `${rows.total_exact ? rows.total_rows.toLocaleString() : rows.total_rows.toLocaleString() + "+"} rows`;
}

export function HistoryPanel({
  open,
  onClose,
  entries,
  models,
  currentId,
  onRestore,
  onClear,
}: {
  open: boolean;
  onClose: () => void;
  entries: HistoryEntry[];
  models: ModelInfo[];
  currentId: string | null;
  onRestore: (entry: HistoryEntry) => void;
  onClear: () => void;
}) {
  // Re-render every 30 s so "2 min ago" stays right.
  const [, setTick] = useState(0);
  useEffect(() => {
    if (!open) return;
    const id = window.setInterval(() => setTick((t) => t + 1), 30000);
    return () => window.clearInterval(id);
  }, [open]);
  const modelName = (id: string) => models.find((m) => m.id === id)?.name ?? id;

  return (
    <Drawer open={open} onClose={onClose} side="right" label="Query history" width="w-[400px]">
      <div className="flex h-16 shrink-0 items-center gap-2 border-b border-line px-5">
        <History className="h-[18px] w-[18px] text-muted" />
        <h2 className="text-[15px] font-semibold">History</h2>
        <span className="text-[13px] text-subtle">this session</span>
        <div className="ml-auto flex items-center gap-1">
          {entries.length > 0 && (
            <Button size="sm" variant="ghost" onClick={onClear}>
              <Trash2 className="h-3.5 w-3.5" /> Clear
            </Button>
          )}
          <IconButton label="Close history" size="sm" onClick={onClose}>
            <X className="h-4 w-4" />
          </IconButton>
        </div>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {entries.length === 0 ? (
          <div className="flex flex-col items-center px-6 py-16 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-full bg-surface-2">
              <History className="h-5 w-5 text-subtle" />
            </div>
            <p className="mt-3 text-sm font-medium">No questions yet</p>
            <p className="mt-1 text-[13px] text-subtle">Questions you ask in this session show up here. Click one to bring it back.</p>
          </div>
        ) : (
          <ul className="space-y-1.5">
            {entries.map((entry) => (
              <li key={entry.id}>
                <button
                  type="button"
                  onClick={() => {
                    onRestore(entry);
                    onClose();
                  }}
                  className={cx(
                    "w-full rounded-xl border px-3.5 py-3 text-left transition-colors",
                    entry.id === currentId ? "border-primary/40 bg-primary-soft/60" : "border-line bg-surface hover:bg-surface-2",
                  )}
                >
                  <div className="flex items-start gap-2.5">
                    <span className="mt-0.5 shrink-0">
                      <StatusIcon entry={entry} />
                    </span>
                    <span className="line-clamp-2 min-w-0 flex-1 text-sm leading-5 font-medium">{entry.request.question}</span>
                  </div>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 pl-[26px] text-xs text-subtle">
                    <span className="font-mono">{entry.request.db_id}</span>
                    <span aria-hidden>·</span>
                    <span>{modelName(entry.request.model_id)}</span>
                    <span aria-hidden>·</span>
                    <span>{summary(entry)}</span>
                    <span className="ml-auto">{timeAgo(entry.at)}</span>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </Drawer>
  );
}
