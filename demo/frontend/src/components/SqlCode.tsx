import { useMemo, type KeyboardEvent } from "react";
import { tokenize } from "../utils/sql";
import { cx } from "../utils/format";

const CODE_TEXT = "font-mono text-[14px] leading-6 [tab-size:2] whitespace-pre-wrap break-words";

export function HighlightedSql({ sql, className }: { sql: string; className?: string }) {
  const tokens = useMemo(() => tokenize(sql), [sql]);
  return (
    <code className={cx(CODE_TEXT, "block", className)}>
      {tokens.map((t, i) =>
        t.kind === "space" || t.kind === "punct" ? (
          <span key={i}>{t.text}</span>
        ) : (
          <span key={i} className={`tok-${t.kind}`}>
            {t.text}
          </span>
        ),
      )}
    </code>
  );
}

/** A textarea over a highlighted copy of its text, so editing keeps syntax colors. */
export function SqlEditor({
  value,
  onChange,
  onSubmit,
  label,
  autoFocus,
}: {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  label: string;
  autoFocus?: boolean;
}) {
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      onSubmit();
    } else if (e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      const el = e.currentTarget;
      const { selectionStart: start, selectionEnd: end } = el;
      const next = value.slice(0, start) + "  " + value.slice(end);
      onChange(next);
      requestAnimationFrame(() => el.setSelectionRange(start + 2, start + 2));
    }
  };
  return (
    <div className="relative">
      {/* The highlighted copy sets the height; the textarea sits on top of it. */}
      <pre aria-hidden="true" className="pointer-events-none m-0 p-0">
        <HighlightedSql sql={value + "\n"} />
      </pre>
      <textarea
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        spellCheck={false}
        autoFocus={autoFocus}
        autoCapitalize="off"
        autoComplete="off"
        autoCorrect="off"
        className={cx(
          CODE_TEXT,
          "absolute inset-0 h-full w-full resize-none overflow-hidden bg-transparent p-0 text-transparent caret-[var(--fg)] focus:outline-none",
          "selection:bg-primary/25 selection:text-transparent",
        )}
      />
    </div>
  );
}
