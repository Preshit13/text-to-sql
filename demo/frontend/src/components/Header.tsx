import { useCallback, useState } from "react";
import { History, Menu, Moon, Settings2, Sun } from "lucide-react";
import type { ModelInfo } from "../types";
import { useDismiss } from "../hooks";
import { cx } from "../utils/format";
import { ModelSelector } from "./ModelSelector";
import { IconButton } from "./ui";

function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="var(--primary)" />
      <ellipse cx="16" cy="10" rx="7.5" ry="2.8" fill="none" stroke="var(--primary-fg)" strokeWidth="2" />
      <path d="M8.5 10v11.5c0 1.6 3.4 2.9 7.5 2.9s7.5-1.3 7.5-2.9V10" fill="none" stroke="var(--primary-fg)" strokeWidth="2" />
      <path d="M8.5 15.8c0 1.6 3.4 2.9 7.5 2.9s7.5-1.3 7.5-2.9" fill="none" stroke="var(--primary-fg)" strokeWidth="2" />
    </svg>
  );
}

function Switch({ checked, onChange, id }: { checked: boolean; onChange: (v: boolean) => void; id: string }) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={cx(
        "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors",
        checked ? "bg-primary" : "bg-surface-3 ring-1 ring-line-strong ring-inset",
      )}
    >
      <span
        className={cx(
          "inline-block h-4 w-4 rounded-full bg-white shadow transition-transform",
          checked ? "translate-x-[18px]" : "translate-x-0.5",
        )}
      />
    </button>
  );
}

function SettingsMenu({
  ambiguityAvailable,
  checkAmbiguity,
  setCheckAmbiguity,
  numCandidates,
}: {
  ambiguityAvailable: boolean;
  checkAmbiguity: boolean;
  setCheckAmbiguity: (v: boolean) => void;
  numCandidates: number;
}) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const ref = useDismiss<HTMLDivElement>(open, close);
  return (
    <div ref={ref} className="relative">
      <IconButton label="Settings" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <Settings2 className="h-[18px] w-[18px]" />
      </IconButton>
      {open && (
        <div className="absolute right-0 z-50 mt-2 w-80 animate-fade-in rounded-2xl border border-line bg-surface p-4 shadow-pop">
          <div className="flex items-start justify-between gap-4">
            <label htmlFor="ambiguity-switch" className="cursor-pointer">
              <span className="block text-sm font-semibold">Ambiguity check</span>
              <span className="mt-0.5 block text-[13px] leading-5 text-muted">
                {ambiguityAvailable
                  ? "Ask a clarifying question when two tables or columns match the question equally well."
                  : "Turned off on the server (demo/config.yaml)."}
              </span>
            </label>
            <Switch
              id="ambiguity-switch"
              checked={ambiguityAvailable && checkAmbiguity}
              onChange={(v) => ambiguityAvailable && setCheckAmbiguity(v)}
            />
          </div>
          <div className="mt-4 border-t border-line pt-3 text-[13px] leading-5 text-muted">
            The model writes <span className="font-semibold text-fg">{numCandidates}</span> beam-search candidates.
            They run in order, and the first one that executes is shown.
          </div>
        </div>
      )}
    </div>
  );
}

export function Header({
  models,
  modelId,
  onModelChange,
  dark,
  onToggleTheme,
  onOpenSidebar,
  showSidebarButton,
  historyCount,
  onOpenHistory,
  ambiguityAvailable,
  checkAmbiguity,
  setCheckAmbiguity,
  numCandidates,
}: {
  models: ModelInfo[];
  modelId: string | null;
  onModelChange: (id: string) => void;
  dark: boolean;
  onToggleTheme: () => void;
  onOpenSidebar: () => void;
  showSidebarButton: boolean;
  historyCount: number;
  onOpenHistory: () => void;
  ambiguityAvailable: boolean;
  checkAmbiguity: boolean;
  setCheckAmbiguity: (v: boolean) => void;
  numCandidates: number;
}) {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-bg/85 backdrop-blur-md">
      <div className="flex h-16 items-center gap-3 px-4 sm:px-6">
        {showSidebarButton && (
          <IconButton label="Open databases and schema" onClick={onOpenSidebar} className="-ml-1">
            <Menu className="h-5 w-5" />
          </IconButton>
        )}
        <div className="flex min-w-0 items-center gap-3">
          <Logo />
          <div className="min-w-0">
            <div className="truncate text-[15px] leading-5 font-semibold tracking-tight">Text-to-SQL Studio</div>
            <div className="hidden truncate text-xs leading-4 text-muted sm:block">
              Ask questions in plain English, get SQL and answers
            </div>
          </div>
        </div>

        <div className="ml-auto flex items-center gap-1.5 sm:gap-2">
          <ModelSelector models={models} value={modelId} onChange={onModelChange} />
          <div className="mx-1 hidden h-6 w-px bg-line sm:block" />
          <button
            type="button"
            onClick={onOpenHistory}
            className="relative inline-flex h-9 items-center gap-2 rounded-lg px-2.5 text-sm font-medium text-muted transition-colors hover:bg-surface-2 hover:text-fg"
            aria-label={`History, ${historyCount} queries`}
            title="History"
          >
            <History className="h-[18px] w-[18px]" />
            <span className="hidden md:inline">History</span>
            {historyCount > 0 && (
              <span className="rounded-full bg-primary-soft px-1.5 text-[11px] leading-[18px] font-semibold text-primary-ink">
                {historyCount}
              </span>
            )}
          </button>
          <SettingsMenu
            ambiguityAvailable={ambiguityAvailable}
            checkAmbiguity={checkAmbiguity}
            setCheckAmbiguity={setCheckAmbiguity}
            numCandidates={numCandidates}
          />
          <IconButton label={dark ? "Switch to light mode" : "Switch to dark mode"} onClick={onToggleTheme}>
            {dark ? <Sun className="h-[18px] w-[18px]" /> : <Moon className="h-[18px] w-[18px]" />}
          </IconButton>
        </div>
      </div>
    </header>
  );
}
