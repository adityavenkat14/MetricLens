import type {
  AnalysisDoc, ChatMsg, Dataset, Experiment, MetricDef, MetricKey, Passage, ProviderInfo, ReportDoc,
} from "./types";

export class ApiError extends Error {
  errors: string[];
  status: number;
  constructor(message: string, errors: string[] = [], status = 0) {
    super(message);
    this.errors = errors;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Cannot reach the MetricLens API. Is the backend running on port 8000?");
  }
  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* not JSON */
    }
    const detail = (body as { detail?: unknown } | null)?.detail;
    if (detail && typeof detail === "object" && "message" in detail) {
      const d = detail as { message: string; errors?: string[] };
      throw new ApiError(d.message, d.errors ?? [], res.status);
    }
    throw new ApiError(typeof detail === "string" ? detail : `Request failed (${res.status})`, [], res.status);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<{ status: string; llm: ProviderInfo; knowledge_base: { status: string; n_chunks: number | null; embedder: string | null }; limits: { max_upload_mb: number; max_rows: number } }>("/api/health"),
  metricDefs: () => request<Record<MetricKey, MetricDef>>("/api/metrics/definitions"),

  datasets: () => request<Dataset[]>("/api/datasets"),
  dataset: (id: number) => request<Dataset>(`/api/datasets/${id}`),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<Dataset>("/api/datasets/upload", { method: "POST", body: fd });
  },
  loadDemo: () => request<Dataset>("/api/datasets/demo", { method: "POST" }),
  deleteDataset: (id: number) => request(`/api/datasets/${id}`, { method: "DELETE" }),

  experiments: () => request<Experiment[]>("/api/experiments"),
  experiment: (id: number) => request<Experiment>(`/api/experiments/${id}`),
  runExperiment: (body: { dataset_id: number; name?: string; config: Record<string, unknown> }) =>
    request<Experiment>("/api/experiments", json(body)),
  deleteExperiment: (id: number) => request(`/api/experiments/${id}`, { method: "DELETE" }),
  samples: (id: number, params: Record<string, string | number | boolean | undefined>) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && q.set(k, String(v)));
    return request<{ total: number; items: Record<string, string | number | null>[] }>(`/api/experiments/${id}/samples?${q}`);
  },
  subset: (id: number, body: Record<string, unknown>) => request<SubsetResult>(`/api/experiments/${id}/subset`, json(body)),
  dashboard: (metric: string, experimentId?: number) =>
    request<DashboardData>(`/api/dashboard?metric=${metric}${experimentId ? `&experiment_id=${experimentId}` : ""}`),

  agentInfo: () => request<ProviderInfo & { tools: { name: string; description: string }[] }>("/api/agent/info"),
  analyses: (id: number) => request<AnalysisDoc[]>(`/api/experiments/${id}/analyses`),
  createAnalysis: (id: number) => request<AnalysisDoc>(`/api/experiments/${id}/analysis`, { method: "POST" }),
  chat: (id: number) => request<ChatMsg[]>(`/api/experiments/${id}/chat`),
  sendChat: (id: number, message: string) => request<ChatMsg>(`/api/experiments/${id}/chat`, json({ message })),
  clearChat: (id: number) => request(`/api/experiments/${id}/chat`, { method: "DELETE" }),

  kbStatus: () => request<KbStatus>("/api/knowledge/status"),
  kbBuild: (force = false) => request<KbStatus>(`/api/knowledge/build?force=${force}`, { method: "POST" }),
  kbSearch: (query: string, k = 5) => request<{ query: string; results: Passage[] }>("/api/knowledge/search", json({ query, k })),
  kbAsk: (query: string, k = 5) =>
    request<{ question: string; answer: string; passages: Passage[]; provider: ProviderInfo; note: string | null }>("/api/knowledge/ask", json({ query, k })),

  reports: () => request<ReportDoc[]>("/api/reports"),
  createReport: (id: number, include_ai_interpretation: boolean) =>
    request<ReportDoc>(`/api/experiments/${id}/reports`, json({ include_ai_interpretation })),
  deleteReport: (id: number) => request(`/api/reports/${id}`, { method: "DELETE" }),
};

export interface KbStatus {
  status: string;
  error: string | null;
  n_chunks: number | null;
  n_pages: number | null;
  embedder: string | null;
  vector_store: string;
  papers: { file: string; title: string; authors: string; year: number | null; short: string }[];
  topics: { id: string; label: string; query: string }[];
}

export interface DashboardData {
  totals: { datasets: number; experiments: number; analyses: number; reports: number };
  recent_experiments: Experiment[];
  current: null | {
    experiment: Experiment;
    metric: MetricKey;
    best_model: { model: string; value: number; tied_with: string[] } | undefined;
    models: { model: string; model_size: number | null; n: number; value: number | null }[];
    metrics_available: MetricKey[];
    status: { level: "ok" | "attention"; emergence_warnings: number; sample_size: string; metrics_disagree_on_winner: boolean };
  };
}

export interface SubsetResult {
  n_samples: number;
  per_model_n: Record<string, number>;
  summary: import("./types").Summary;
  confidence_intervals: import("./types").Statistics["confidence_intervals"];
  trends: import("./types").Trends;
  sample_size: import("./types").Statistics["sample_size"];
}
