import { forwardRef, useEffect, useRef, useState } from "react";
import { ArrowUp, Lightbulb, Sparkles } from "lucide-react";
import type { DatasetId, ExampleQuestion } from "../types";
import { cx } from "../utils/format";
import { Button, Kbd, Spinner } from "./ui";

const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);

export const QuestionInput = forwardRef<
  HTMLTextAreaElement,
  {
    question: string;
    setQuestion: (q: string) => void;
    evidence: string;
    setEvidence: (e: string) => void;
    dataset: DatasetId;
    dbId: string | null;
    examples: ExampleQuestion[] | null;
    examplesLoading: boolean;
    busy: boolean;
    disabledReason: string | null;
    onSubmit: () => void;
  }
>(function QuestionInput(
  { question, setQuestion, evidence, setEvidence, dataset, dbId, examples, examplesLoading, busy, disabledReason, onSubmit },
  ref,
) {
  const innerRef = useRef<HTMLTextAreaElement | null>(null);
  const [focused, setFocused] = useState(false);
  const canSubmit = !busy && !disabledReason && question.trim().length > 0;

  // Grow with the text, up to a limit.
  useEffect(() => {
    const el = innerRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 96), 260)}px`;
  }, [question]);

  const setRefs = (el: HTMLTextAreaElement | null) => {
    innerRef.current = el;
    if (typeof ref === "function") ref(el);
    else if (ref) ref.current = el;
  };

  const submitOnShortcut = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (canSubmit) onSubmit();
    }
  };

  return (
    <div>
      <div
        className={cx(
          "rounded-2xl border bg-surface shadow-card transition-[border-color,box-shadow] duration-150",
          focused ? "border-primary/55 shadow-raised ring-4 ring-primary/10" : "border-line-strong/80",
        )}
      >
        <label htmlFor="question" className="sr-only">
          Your question
        </label>
        <textarea
          id="question"
          ref={setRefs}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={submitOnShortcut}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          maxLength={1000}
          rows={3}
          placeholder={dbId ? `Ask a question about ${dbId.replace(/_/g, " ")}…` : "Pick a database to start…"}
          className="block w-full resize-none bg-transparent px-5 pt-4 pb-2 text-[17px] leading-7 text-fg placeholder:text-subtle focus:outline-none"
        />

        {dataset === "bird" && (
          <div className="mx-4 mb-2 rounded-xl border border-dashed border-line-strong bg-surface-2/60 px-3 py-2 focus-within:border-amber/70">
            <label htmlFor="evidence" className="flex items-center gap-1.5 text-[11.5px] font-semibold tracking-wide text-amber-ink uppercase">
              <Lightbulb className="h-3.5 w-3.5" aria-hidden />
              Evidence <span className="font-normal tracking-normal text-subtle normal-case">(optional hint, as in BIRD)</span>
            </label>
            <textarea
              id="evidence"
              value={evidence}
              onChange={(e) => setEvidence(e.target.value)}
              onKeyDown={submitOnShortcut}
              rows={1}
              maxLength={1000}
              placeholder="e.g. eligible free rate = `Free Meal Count (K-12)` / `Enrollment (K-12)`"
              className="mt-1 block w-full resize-y bg-transparent font-mono text-[13px] leading-5 text-fg placeholder:text-subtle focus:outline-none"
            />
          </div>
        )}

        <div className="flex items-center gap-3 px-4 pt-1 pb-3">
          <span className="hidden items-center gap-1 text-xs text-subtle sm:inline-flex">
            <Kbd>{isMac ? "⌘" : "Ctrl"}</Kbd>
            <Kbd>Enter</Kbd>
            <span className="ml-1">to generate</span>
          </span>
          <span className="ml-auto text-xs text-subtle tabular-nums">{question.length > 800 ? `${question.length}/1000` : ""}</span>
          <Button
            variant="primary"
            size="lg"
            onClick={onSubmit}
            disabled={!canSubmit}
            title={disabledReason ?? undefined}
            className="min-w-[132px]"
          >
            {busy ? (
              <>
                <Spinner /> Generating
              </>
            ) : (
              <>
                Generate SQL <ArrowUp className="h-4 w-4" aria-hidden />
              </>
            )}
          </Button>
        </div>
      </div>

      {disabledReason && <p className="mt-2 text-[13px] text-danger">{disabledReason}</p>}

      <div className="mt-4">
        <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-muted">
          <Sparkles className="h-3.5 w-3.5 text-amber" aria-hidden />
          Try an example
        </div>
        <div className="flex flex-wrap gap-2" aria-busy={examplesLoading}>
          {examplesLoading &&
            [180, 240, 150, 210].map((w, i) => <div key={i} className="skeleton h-8 rounded-full" style={{ width: w }} />)}
          {!examplesLoading &&
            examples?.map((ex) => (
              <button
                key={ex.question}
                type="button"
                onClick={() => {
                  setQuestion(ex.question);
                  setEvidence(ex.evidence ?? "");
                  innerRef.current?.focus();
                }}
                title={ex.evidence ? `Evidence: ${ex.evidence}` : undefined}
                className={cx(
                  "max-w-full truncate rounded-full border border-line bg-surface px-3.5 py-1.5 text-[13px] text-muted shadow-card transition-colors",
                  "hover:border-primary/40 hover:bg-primary-soft hover:text-primary-ink",
                  question === ex.question && "border-primary/40 bg-primary-soft text-primary-ink",
                )}
              >
                {ex.question}
              </button>
            ))}
          {!examplesLoading && examples?.length === 0 && <span className="text-[13px] text-subtle">No examples for this database.</span>}
        </div>
      </div>
    </div>
  );
});
