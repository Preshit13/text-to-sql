import { useCallback, useEffect, useRef, useState } from "react";

/** useState that is saved in localStorage (or sessionStorage) under ``key``. */
export function usePersistentState<T>(key: string, initial: T, storage: "local" | "session" = "local") {
  const store = storage === "local" ? window.localStorage : window.sessionStorage;
  const [value, setValue] = useState<T>(() => {
    try {
      const saved = store.getItem(key);
      return saved === null ? initial : (JSON.parse(saved) as T);
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      store.setItem(key, JSON.stringify(value));
    } catch {
      // Storage full or disabled: keep the value in memory only.
    }
  }, [key, value, store]);
  return [value, setValue] as const;
}

export type ThemeChoice = "light" | "dark" | "system";

/** Light/dark theme. Follows the system setting until the user picks one. */
export function useTheme() {
  const [choice, setChoice] = usePersistentState<ThemeChoice>("t2s.theme", "system");
  const [systemDark, setSystemDark] = useState(
    () => window.matchMedia("(prefers-color-scheme: dark)").matches,
  );
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  const dark = choice === "dark" || (choice === "system" && systemDark);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  const toggle = useCallback(() => setChoice(dark ? "light" : "dark"), [dark, setChoice]);
  return { dark, choice, setChoice, toggle };
}

/** Milliseconds since ``active`` became true; 0 while inactive. */
export function useElapsed(active: boolean) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!active) {
      setElapsed(0);
      return;
    }
    const start = performance.now();
    const id = window.setInterval(() => setElapsed(performance.now() - start), 100);
    return () => window.clearInterval(id);
  }, [active]);
  return elapsed;
}

/** Calls ``onOutside`` on a click outside ``ref`` or on Escape, while ``active``. */
export function useDismiss<T extends HTMLElement>(active: boolean, onOutside: () => void) {
  const ref = useRef<T>(null);
  useEffect(() => {
    if (!active) return;
    const onPointer = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onOutside();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onOutside();
    };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [active, onOutside]);
  return ref;
}

/** True when the viewport is at least ``px`` wide. */
export function useMinWidth(px: number) {
  const query = `(min-width: ${px}px)`;
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const onChange = (e: MediaQueryListEvent) => setMatches(e.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, [query]);
  return matches;
}
