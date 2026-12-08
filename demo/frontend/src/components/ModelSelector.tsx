import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Cpu } from "lucide-react";
import type { ModelInfo } from "../types";
import { useDismiss } from "../hooks";
import { cx } from "../utils/format";
import { Badge } from "./ui";

function StatusBadge({ model }: { model: ModelInfo }) {
  if (model.status === "coming_soon") return <Badge tone="outline">Coming soon</Badge>;
  if (model.status === "unavailable") return <Badge tone="danger">Unavailable</Badge>;
  if (model.status === "ready") return <Badge tone="success">Loaded</Badge>;
  return null;
}

function selectable(model: ModelInfo) {
  return model.status === "ready" || model.status === "available";
}

/** The model menu in the header: a listbox with keyboard support. */
export function ModelSelector({
  models,
  value,
  onChange,
}: {
  models: ModelInfo[];
  value: string | null;
  onChange: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const close = useCallback(() => setOpen(false), []);
  const ref = useDismiss<HTMLDivElement>(open, close);
  const listRef = useRef<HTMLUListElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const current = models.find((m) => m.id === value) ?? null;

  useEffect(() => {
    if (open) {
      const index = Math.max(0, models.findIndex((m) => m.id === value));
      setActive(index);
      requestAnimationFrame(() => listRef.current?.focus());
    }
  }, [open, models, value]);

  const move = (delta: number) => {
    if (!models.length) return;
    let next = active;
    for (let step = 0; step < models.length; step++) {
      next = (next + delta + models.length) % models.length;
      if (selectable(models[next])) break;
    }
    setActive(next);
  };

  const choose = (model: ModelInfo) => {
    if (!selectable(model)) return;
    onChange(model.id);
    setOpen(false);
    buttonRef.current?.focus();
  };

  const onListKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      move(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      move(-1);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (models[active]) choose(models[active]);
    } else if (e.key === "Tab") {
      setOpen(false);
    }
  };

  return (
    <div ref={ref} className="relative">
      <button
        ref={buttonRef}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Model"
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            setOpen(true);
          }
        }}
        className={cx(
          "flex h-10 max-w-[min(360px,52vw)] items-center gap-2.5 rounded-xl border border-line-strong bg-surface pr-2.5 pl-3 text-left shadow-card transition-colors hover:bg-surface-2",
          open && "border-primary/60 ring-4 ring-primary/10",
        )}
      >
        <Cpu className="h-4 w-4 shrink-0 text-primary" aria-hidden />
        <span className="min-w-0 flex-1">
          <span className="block text-[10.5px] leading-3 font-medium tracking-wide text-subtle uppercase">Model</span>
          <span className="block truncate text-sm leading-5 font-semibold">{current?.name ?? "No model available"}</span>
        </span>
        <ChevronDown className={cx("h-4 w-4 shrink-0 text-subtle transition-transform", open && "rotate-180")} aria-hidden />
      </button>

      {open && (
        <ul
          ref={listRef}
          role="listbox"
          tabIndex={-1}
          aria-label="Choose a model"
          aria-activedescendant={models[active] ? `model-${models[active].id}` : undefined}
          onKeyDown={onListKey}
          className="absolute right-0 z-50 mt-2 w-[380px] max-w-[92vw] animate-fade-in rounded-2xl border border-line bg-surface p-1.5 shadow-pop outline-none"
        >
          {models.map((model, i) => {
            const enabled = selectable(model);
            const selected = model.id === value;
            return (
              <li
                key={model.id}
                id={`model-${model.id}`}
                role="option"
                aria-selected={selected}
                aria-disabled={!enabled}
                onMouseEnter={() => enabled && setActive(i)}
                onClick={() => choose(model)}
                className={cx(
                  "flex cursor-pointer items-start gap-3 rounded-xl px-3 py-2.5 transition-colors",
                  i === active && enabled && "bg-surface-2",
                  !enabled && "cursor-not-allowed opacity-60",
                )}
              >
                <span
                  className={cx(
                    "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border",
                    selected ? "border-primary bg-primary text-primary-fg" : "border-line-strong",
                  )}
                >
                  {selected && <Check className="h-3 w-3" strokeWidth={3} aria-hidden />}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold">{model.name}</span>
                    <StatusBadge model={model} />
                  </span>
                  <span className="mt-0.5 block text-[13px] leading-5 text-muted">{model.description}</span>
                  {model.status === "unavailable" && model.reason && (
                    <span className="mt-1 block text-xs text-danger">{model.reason}</span>
                  )}
                  {model.trained_on.length > 0 && enabled && (
                    <span className="mt-1 block text-xs text-subtle">
                      Trained on {model.trained_on.map((d) => (d === "bird" ? "BIRD" : "Spider")).join(" + ")}
                    </span>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
