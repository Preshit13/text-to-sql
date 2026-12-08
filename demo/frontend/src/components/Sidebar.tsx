import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronRight, Database, KeyRound, Link2, Search, Table2, X } from "lucide-react";
import type { DatasetId, DatasetInfo, SchemaInfo, TableInfo } from "../types";
import { cx, plural } from "../utils/format";
import { IconButton, SectionLabel } from "./ui";

// ---------------------------------------------------------------------------
// Dataset toggle
// ---------------------------------------------------------------------------

function DatasetToggle({
  datasets,
  value,
  onChange,
}: {
  datasets: DatasetInfo[];
  value: DatasetId;
  onChange: (id: DatasetId) => void;
}) {
  const all: { id: DatasetId; name: string; hint: string }[] = [
    { id: "spider", name: "Spider", hint: "cross-domain" },
    { id: "bird", name: "BIRD", hint: "large, real-world" },
  ];
  return (
    <div role="radiogroup" aria-label="Dataset" className="grid grid-cols-2 gap-1 rounded-xl bg-surface-2 p-1 ring-1 ring-line ring-inset">
      {all.map((d) => {
        const available = datasets.some((x) => x.id === d.id);
        const selected = value === d.id;
        return (
          <button
            key={d.id}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={!available}
            title={available ? undefined : `${d.name} data not found on the server`}
            onClick={() => onChange(d.id)}
            className={cx(
              "rounded-lg px-3 py-1.5 text-left transition-all duration-150",
              selected ? "bg-surface shadow-raised ring-1 ring-line" : "hover:bg-surface/60",
              !available && "cursor-not-allowed opacity-50",
            )}
          >
            <span className={cx("block text-sm font-semibold", selected ? "text-fg" : "text-muted")}>{d.name}</span>
            <span className="block text-[11px] leading-4 text-subtle">{available ? d.hint : "not installed"}</span>
          </button>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Database picker
// ---------------------------------------------------------------------------

function prettyName(dbId: string) {
  return dbId.replace(/_/g, " ");
}

function DatabasePicker({
  dataset,
  value,
  onChange,
}: {
  dataset: DatasetInfo | undefined;
  value: string | null;
  onChange: (dbId: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const listRef = useRef<HTMLUListElement>(null);
  const databases = dataset?.databases ?? [];
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase().replace(/\s+/g, "_");
    return q ? databases.filter((d) => d.db_id.toLowerCase().includes(q)) : databases;
  }, [databases, query]);

  useEffect(() => setActive(0), [query, dataset?.id]);
  useEffect(() => {
    const index = filtered.findIndex((d) => d.db_id === value);
    if (index >= 0 && !query) setActive(index);
  }, [value, filtered, query]);
  useEffect(() => {
    listRef.current?.querySelector<HTMLElement>(`[data-index="${active}"]`)?.scrollIntoView({ block: "nearest" });
  }, [active]);

  const onKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((a) => Math.min(a + 1, filtered.length - 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => Math.max(a - 1, 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (filtered[active]) onChange(filtered[active].db_id);
    } else if (e.key === "Escape" && query) {
      setQuery("");
    }
  };

  return (
    <div>
      <SectionLabel right={<span className="text-[11px] text-subtle">{databases.length} databases</span>}>
        Database
      </SectionLabel>
      <div className="relative">
        <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-subtle" aria-hidden />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKey}
          placeholder="Search databases"
          aria-label="Search databases"
          aria-controls="database-list"
          aria-activedescendant={filtered[active] ? `db-${filtered[active].db_id}` : undefined}
          className="h-9 w-full rounded-lg border border-line bg-surface pr-8 pl-9 text-sm placeholder:text-subtle focus:border-primary/60 focus:ring-4 focus:ring-primary/10 focus:outline-none [&::-webkit-search-cancel-button]:hidden"
        />
        {query && (
          <button
            type="button"
            onClick={() => setQuery("")}
            aria-label="Clear search"
            className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-subtle hover:text-fg"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      <ul
        id="database-list"
        ref={listRef}
        role="listbox"
        aria-label="Databases"
        className="mt-2 max-h-[208px] space-y-0.5 overflow-y-auto pr-1"
      >
        {filtered.map((db, i) => {
          const selected = db.db_id === value;
          return (
            <li
              key={db.db_id}
              id={`db-${db.db_id}`}
              data-index={i}
              role="option"
              aria-selected={selected}
              onClick={() => onChange(db.db_id)}
              onMouseEnter={() => setActive(i)}
              className={cx(
                "group flex cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-[7px] text-sm transition-colors",
                selected ? "bg-primary-soft text-primary-ink" : i === active ? "bg-surface-2" : "hover:bg-surface-2",
              )}
            >
              <Database
                className={cx("h-4 w-4 shrink-0", selected ? "text-primary" : "text-subtle group-hover:text-muted")}
                aria-hidden
              />
              <span className={cx("min-w-0 flex-1 truncate", selected && "font-semibold")} title={db.db_id}>
                {prettyName(db.db_id)}
              </span>
              <span className={cx("shrink-0 text-xs tabular-nums", selected ? "text-primary-ink/80" : "text-subtle")}>
                {plural(db.table_count, "table")}
              </span>
            </li>
          );
        })}
        {filtered.length === 0 && (
          <li className="px-2.5 py-6 text-center text-sm text-subtle">No database matches “{query}”.</li>
        )}
      </ul>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Schema explorer
// ---------------------------------------------------------------------------

export interface SchemaHighlights {
  tablesUsed: string[];
  columnsUsed: [string, string][];
  retrievedTables: string[] | null;
}

function KeyBadge({ kind, title }: { kind: "PK" | "FK"; title: string }) {
  return (
    <span
      title={title}
      className={cx(
        "inline-flex h-4 items-center gap-0.5 rounded px-1 text-[9.5px] font-bold tracking-wide",
        kind === "PK" ? "bg-amber-soft text-amber-ink" : "bg-surface-3 text-muted",
      )}
    >
      {kind === "PK" ? <KeyRound className="h-2.5 w-2.5" aria-hidden /> : <Link2 className="h-2.5 w-2.5" aria-hidden />}
      {kind}
    </span>
  );
}

function TableNode({
  table,
  open,
  onToggle,
  used,
  retrieved,
  dimmed,
  usedColumns,
}: {
  table: TableInfo;
  open: boolean;
  onToggle: () => void;
  used: boolean;
  retrieved: boolean;
  dimmed: boolean;
  usedColumns: Set<string>;
}) {
  return (
    <li
      className={cx(
        "rounded-xl border transition-[background-color,border-color,opacity] duration-200",
        used ? "border-primary/40 bg-primary-soft/60" : "border-transparent",
        dimmed && !used && "opacity-55",
      )}
    >
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center gap-2 rounded-xl px-2 py-1.5 text-left hover:bg-surface-2/70"
      >
        <ChevronRight
          className={cx("h-3.5 w-3.5 shrink-0 text-subtle transition-transform duration-150", open && "rotate-90")}
          aria-hidden
        />
        <Table2 className={cx("h-4 w-4 shrink-0", used ? "text-primary" : "text-subtle")} aria-hidden />
        <span className={cx("min-w-0 flex-1 truncate font-mono text-[13px]", used ? "font-semibold text-primary-ink" : "text-fg")}>
          {table.name}
        </span>
        {retrieved && (
          <span
            title="Kept by table retrieval"
            className="h-2 w-2 shrink-0 rounded-full border-2 border-amber bg-amber-soft"
            aria-label="retrieved"
          />
        )}
        {used && <span className="sr-only">(used by the query)</span>}
        <span className="shrink-0 text-[11px] text-subtle tabular-nums">{table.columns.length}</span>
      </button>
      {open && (
        <ul className="pb-1.5 pl-[30px] pr-2">
          {table.columns.map((col) => {
            const colUsed = usedColumns.has(col.name.toLowerCase());
            const fkTitle = col.references.map((r) => `→ ${r.table}.${r.column}`).join(", ");
            return (
              <li key={col.name} className="flex items-center gap-1.5 py-[3px] text-[12.5px]">
                <span
                  className={cx(
                    "min-w-0 truncate font-mono",
                    colUsed ? "rounded bg-primary/15 px-1 font-semibold text-primary-ink" : "text-muted",
                  )}
                  title={col.name}
                >
                  {col.name}
                </span>
                {col.is_primary_key && <KeyBadge kind="PK" title="Primary key" />}
                {col.references.length > 0 && <KeyBadge kind="FK" title={`Foreign key ${fkTitle}`} />}
                <span className="ml-auto shrink-0 pl-2 font-mono text-[11px] text-subtle">{col.type}</span>
              </li>
            );
          })}
        </ul>
      )}
    </li>
  );
}

function Legend({ items }: { items: { swatch: ReactNode; label: string }[] }) {
  return (
    <div className="mb-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted">
      {items.map((item) => (
        <span key={item.label} className="inline-flex items-center gap-1.5">
          {item.swatch}
          {item.label}
        </span>
      ))}
    </div>
  );
}

function SchemaExplorer({
  schema,
  loading,
  error,
  highlights,
}: {
  schema: SchemaInfo | null;
  loading: boolean;
  error: string | null;
  highlights: SchemaHighlights | null;
}) {
  const [openTables, setOpenTables] = useState<Set<string>>(new Set());
  const [filter, setFilter] = useState("");

  // Open the first tables of a new schema, so it doesn't look empty.
  useEffect(() => {
    if (schema) setOpenTables(new Set(schema.tables.length <= 4 ? schema.tables.map((t) => t.name) : []));
    setFilter("");
  }, [schema]);

  // After a query, open the tables it used.
  useEffect(() => {
    if (highlights?.tablesUsed.length) {
      setOpenTables((prev) => new Set([...prev, ...highlights.tablesUsed]));
    }
  }, [highlights]);

  const used = new Set((highlights?.tablesUsed ?? []).map((t) => t.toLowerCase()));
  const retrieved = highlights?.retrievedTables
    ? new Set(highlights.retrievedTables.map((t) => t.toLowerCase()))
    : null;
  const columnsByTable = new Map<string, Set<string>>();
  for (const [t, c] of highlights?.columnsUsed ?? []) {
    const key = t.toLowerCase();
    if (!columnsByTable.has(key)) columnsByTable.set(key, new Set());
    columnsByTable.get(key)!.add(c.toLowerCase());
  }

  const tables = useMemo(() => {
    if (!schema) return [];
    const q = filter.trim().toLowerCase();
    if (!q) return schema.tables;
    return schema.tables.filter(
      (t) => t.name.toLowerCase().includes(q) || t.columns.some((c) => c.name.toLowerCase().includes(q)),
    );
  }, [schema, filter]);

  const allOpen = schema ? schema.tables.every((t) => openTables.has(t.name)) : false;

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <SectionLabel
        right={
          schema && (
            <button
              type="button"
              className="rounded px-1 text-[11px] font-medium text-muted hover:text-fg"
              onClick={() => setOpenTables(allOpen ? new Set() : new Set(schema.tables.map((t) => t.name)))}
            >
              {allOpen ? "Collapse all" : "Expand all"}
            </button>
          )
        }
      >
        Schema
      </SectionLabel>

      {highlights && (used.size > 0 || retrieved) && (
        <Legend
          items={[
            ...(used.size
              ? [{ swatch: <span className="h-2.5 w-2.5 rounded-sm border border-primary/50 bg-primary-soft" />, label: "Used by the query" }]
              : []),
            ...(retrieved
              ? [{ swatch: <span className="h-2 w-2 rounded-full border-2 border-amber bg-amber-soft" />, label: "Kept by retrieval" }]
              : []),
          ]}
        />
      )}

      {schema && schema.tables.length > 6 && (
        <div className="relative mb-2">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-subtle" aria-hidden />
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter tables and columns"
            aria-label="Filter tables and columns"
            className="h-8 w-full rounded-lg border border-line bg-surface pr-2 pl-8 text-[13px] placeholder:text-subtle focus:border-primary/60 focus:ring-4 focus:ring-primary/10 focus:outline-none"
          />
        </div>
      )}

      <div className="-mx-1 min-h-0 flex-1 overflow-y-auto px-1 pb-4">
        {loading && (
          <div className="space-y-2.5 pt-1" aria-label="Loading schema">
            {[70, 55, 80, 45, 60].map((w, i) => (
              <div key={i} className="flex items-center gap-2 px-2">
                <div className="skeleton h-4 w-4" />
                <div className="skeleton h-3.5" style={{ width: `${w}%` }} />
              </div>
            ))}
          </div>
        )}
        {error && !loading && <p className="rounded-lg bg-danger-soft px-3 py-2 text-[13px] text-danger">{error}</p>}
        {schema && !loading && (
          <ul className="space-y-0.5">
            {tables.map((table) => {
              const key = table.name.toLowerCase();
              return (
                <TableNode
                  key={table.name}
                  table={table}
                  open={openTables.has(table.name) || (filter.trim() !== "" && tables.length <= 8)}
                  onToggle={() =>
                    setOpenTables((prev) => {
                      const next = new Set(prev);
                      if (next.has(table.name)) next.delete(table.name);
                      else next.add(table.name);
                      return next;
                    })
                  }
                  used={used.has(key)}
                  retrieved={retrieved?.has(key) ?? false}
                  dimmed={retrieved !== null && !retrieved.has(key)}
                  usedColumns={columnsByTable.get(key) ?? new Set()}
                />
              );
            })}
            {tables.length === 0 && <li className="px-2 py-4 text-center text-[13px] text-subtle">Nothing matches.</li>}
          </ul>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Sidebar
// ---------------------------------------------------------------------------

export function Sidebar({
  datasets,
  dataset,
  onDatasetChange,
  dbId,
  onDbChange,
  schema,
  schemaLoading,
  schemaError,
  highlights,
  onClose,
}: {
  datasets: DatasetInfo[];
  dataset: DatasetId;
  onDatasetChange: (d: DatasetId) => void;
  dbId: string | null;
  onDbChange: (db: string) => void;
  schema: SchemaInfo | null;
  schemaLoading: boolean;
  schemaError: string | null;
  highlights: SchemaHighlights | null;
  onClose?: () => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col gap-5 p-4">
      {onClose && (
        <div className="-mb-2 flex items-center justify-between">
          <span className="text-sm font-semibold">Databases</span>
          <IconButton label="Close" size="sm" onClick={onClose}>
            <X className="h-4 w-4" />
          </IconButton>
        </div>
      )}
      <DatasetToggle datasets={datasets} value={dataset} onChange={onDatasetChange} />
      <DatabasePicker dataset={datasets.find((d) => d.id === dataset)} value={dbId} onChange={onDbChange} />
      <div className="h-px shrink-0 bg-line" />
      <SchemaExplorer schema={schema} loading={schemaLoading} error={schemaError} highlights={highlights} />
    </div>
  );
}
