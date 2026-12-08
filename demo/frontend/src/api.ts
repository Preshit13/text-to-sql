import type {
  DatasetId,
  DatasetInfo,
  ExampleQuestion,
  ExecuteResponse,
  Health,
  ModelsResponse,
  QueryRequest,
  QueryResponse,
  SchemaInfo,
} from "./types";

/** An error from the backend ({"error": {code, message}}) or from the network. */
export class ApiError extends Error {
  code: string;
  status: number;
  constructor(message: string, code: string, status: number) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit & { signal?: AbortSignal }): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(
      "Can't reach the demo server. Check that the backend is running (python -m demo.backend).",
      "network_error",
      0,
    );
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // Not JSON (e.g. a proxy error page).
  }
  if (!response.ok) {
    const error = (body as { error?: { code?: string; message?: string } } | null)?.error;
    const fallback =
      response.status === 502 || response.status === 504
        ? "The demo server isn't responding. Check that the backend is running."
        : `The server answered with an error (${response.status}).`;
    throw new ApiError(error?.message ?? fallback, error?.code ?? "http_error", response.status);
  }
  return body as T;
}

const enc = encodeURIComponent;

export const api = {
  health: () => request<Health>("/api/health"),
  models: () => request<ModelsResponse>("/api/models"),
  databases: () => request<{ datasets: DatasetInfo[] }>("/api/databases"),
  schema: (dataset: DatasetId, dbId: string) =>
    request<SchemaInfo>(`/api/databases/${enc(dataset)}/${enc(dbId)}/schema`),
  examples: (dataset: DatasetId, dbId: string) =>
    request<{ examples: ExampleQuestion[] }>(`/api/databases/${enc(dataset)}/${enc(dbId)}/examples`),
  query: (body: QueryRequest, signal?: AbortSignal) =>
    request<QueryResponse>("/api/query", { method: "POST", body: JSON.stringify(body), signal }),
  execute: (body: { sql: string; dataset: DatasetId; db_id: string }) =>
    request<ExecuteResponse>("/api/execute", { method: "POST", body: JSON.stringify(body) }),
};
