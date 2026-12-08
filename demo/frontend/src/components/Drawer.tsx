import { useEffect, useRef, type ReactNode } from "react";
import { cx } from "../utils/format";

/** A slide-over panel with a backdrop. Escape and a backdrop click close it; focus moves into it. */
export function Drawer({
  open,
  onClose,
  side,
  label,
  children,
  width = "w-[340px]",
}: {
  open: boolean;
  onClose: () => void;
  side: "left" | "right";
  label: string;
  children: ReactNode;
  width?: string;
}) {
  const panelRef = useRef<HTMLDivElement>(null);
  const previous = useRef<HTMLElement | null>(null);
  // Kept in a ref so a new onClose function on every parent render doesn't re-run the effect.
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    previous.current = document.activeElement as HTMLElement | null;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    document.addEventListener("keydown", onKey);
    requestAnimationFrame(() => panelRef.current?.focus());
    return () => {
      document.removeEventListener("keydown", onKey);
      previous.current?.focus?.();
    };
  }, [open]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40">
      <div className="absolute inset-0 animate-fade-in bg-[#1b1512]/35 backdrop-blur-[2px]" onClick={onClose} aria-hidden />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={label}
        tabIndex={-1}
        className={cx(
          "absolute inset-y-0 flex max-w-[92vw] flex-col border-line bg-surface shadow-pop outline-none",
          width,
          side === "left" ? "left-0 animate-slide-in-left border-r" : "right-0 animate-slide-in border-l",
        )}
      >
        {children}
      </div>
    </div>
  );
}
