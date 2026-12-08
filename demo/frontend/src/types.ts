export type DatasetId = "spider" | "bird";

export type ModelStatus = "ready" | "available" | "coming_soon" | "unavailable";

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  type: string;
  enabled: boolean;
  status: ModelStatus;
  reason: string | null;
  trained_on: string[];
  loaded_datasets: string[];
}

export interface ModelsResponse {
  models: ModelInfo[];
  default_model: string | null;
}

export interface DatabaseInfo {
  db_id: string;
  table_count: number;
  question_count: number;
}

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  split: string;
  databases: DatabaseInfo[];
}

export interface Health {
  status: string;
  datasets: string[];
  models_loaded: string[];
  features: {
    ambiguity_check: boolean;
    num_candidates: number;
    row_cap: number;
    timeout_seconds: number;
  };
}

export interface ColumnInfo {
  name: string;
  type: string;
  is_primary_key: boolean;
  references: { table: string; column: string }[];
}

export interface TableInfo {
  name: string;
  primary_key: string[];
  columns: ColumnInfo[];
}

export interface SchemaInfo {
  db_id: string;
  tables: TableInfo[];
  foreign_keys: { from_table: string; from_column: string; to_table: string; to_column: string }[];
}

export interface ExampleQuestion {
  question: string;
  evidence: string | null;
}

export interface Attempt {
  index: number;
  sql: string;
  status: "ok" | "error" | "skipped";
  error: string | null;
  execution_ms: number | null;
}

export type Cell = string | number | boolean | null;

export interface RowsPayload {
  columns: string[];
  rows: Cell[][];
  row_count: number;
  total_rows: number;
  total_exact: boolean;
  truncated: boolean;
  execution_ms: number | null;
}

interface QueryBase {
  question: string;
  evidence: string | null;
  dataset: DatasetId;
  db_id: string;
  model_id: string;
  clarification: string | null;
  ambiguity_ms: number | null;
}

export interface ClarifyOption {
  label: string;
  value: string;
  item: string;
}

export interface ClarifyResponse extends QueryBase {
  status: "clarify";
  clarification_request: {
    question: string;
    options: ClarifyOption[];
    score: number;
  };
}

export interface SqlResponse extends QueryBase, RowsPayload {
  status: "ok" | "failed";
  sql: string;
  chosen_index: number | null;
  attempts: Attempt[];
  model_latency_ms: number;
  model_was_loaded: boolean;
  tables_used: string[];
  columns_used: [string, string][];
  retrieved_tables: string[] | null;
  error?: string;
}

export type QueryResponse = ClarifyResponse | SqlResponse;

export interface ExecuteResponse extends RowsPayload {
  status: "ok";
  sql: string;
  tables_used: string[];
  columns_used: [string, string][];
}

export interface QueryRequest {
  question: string;
  dataset: DatasetId;
  db_id: string;
  evidence: string | null;
  model_id: string;
  check_ambiguity: boolean;
  clarification: string | null;
}

/** What the results panel shows: a model answer, possibly re-run with edited SQL. */
export interface ResultState {
  response: QueryResponse;
  /** Set after "Edit and run": the user's SQL and its rows replace the model's in the view. */
  edited: ExecuteResponse | null;
}

export interface HistoryEntry {
  id: string;
  at: number;
  request: QueryRequest;
  result: ResultState;
}
