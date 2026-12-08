export type MetricKey = "exact_match" | "sample_correct" | "token_accuracy" | "edit_similarity" | "edit_distance" | "brier";

export interface MetricDef {
  label: string;
  short: string;
  direction: "higher" | "lower";
  kind: "continuous" | "discontinuous";
  range: string;
  definition: string;
  why: string;
}

export interface Dataset {
  id: number;
  name: string;
  filename: string;
  source: "upload" | "demo";
  n_rows: number;
  n_models: number;
  n_tasks: number;
  has_model_size: boolean;
  has_probability: boolean;
  columns: string[];
  warnings: string[];
  created_at: string;
  experiment_count: number;
  preview?: Record<string, string | number | null>[];
  tasks?: string[];
  models?: string[];
}

export type MetricValues = Partial<Record<MetricKey, number | null>>;

export interface ModelRow {
  model: string;
  model_size: number | null;
  n: number;
  metrics: MetricValues;
}

export interface Summary {
  n_samples: number;
  n_models: number;
  n_tasks: number;
  model_order: string[];
  tasks: string[];
  has_model_size: boolean;
  metrics_available: MetricKey[];
  models: ModelRow[];
  by_task: (ModelRow & { task: string })[];
  best_by_metric: Partial<Record<MetricKey, { model: string; value: number; tied_with: string[] }>>;
}

export interface CI {
  mean: number | null;
  lo: number | null;
  hi: number | null;
  se: number | null;
  n: number;
  wilson?: [number, number];
}

export interface TrendShape {
  metric: MetricKey;
  values: number[];
  normalized: number[];
  max_step_share: number;
  max_step_between: [number, number] | null;
  net_change: number;
  monotonic: boolean;
  r2_vs_x: number | null;
  shape: "gradual" | "abrupt" | "mixed" | "flat" | "too_few_points";
}

export interface EmergenceWarning {
  scope: string;
  discontinuous_metric: MetricKey;
  continuous_metric: MetricKey;
  also_affects: MetricKey[];
  severity: "high" | "moderate";
  signals: string[];
  title: string;
  message: string;
  x_axis: string;
}

export interface Trends {
  x_axis: string;
  has_model_size: boolean;
  model_order: string[];
  scopes: { scope: string; models: string[]; x: number[]; shapes: Record<string, TrendShape> }[];
  emergence_warnings: EmergenceWarning[];
  thresholds: Record<string, number>;
}

export interface SizeRow {
  model: string;
  task: string | null;
  n: number;
  exact_match: number;
  resolution: number | null;
  wilson_95: [number, number];
  half_width: number;
  zero_success_upper_bound: number | null;
  required_n_for_margin: number;
  min_detectable_difference: number;
  status: "adequate" | "limited" | "insufficient";
}

export interface DiffCI {
  diff: number;
  lo: number;
  hi: number;
  excludes_zero: boolean;
  paired: boolean;
  relative_change: number | null;
  direction: string;
}

export interface Statistics {
  confidence_intervals: {
    n_resamples: number;
    ci_level: number;
    seed: number;
    method: string;
    models: Record<string, Partial<Record<MetricKey, CI>>>;
    by_task: { task: string; model: string; n: number; metrics: Partial<Record<MetricKey, CI>> }[];
  };
  sample_size: { target_margin: number; overall_status: string; per_model: SizeRow[]; per_model_task: SizeRow[]; notes: string[] };
  variability: Record<string, Partial<Record<MetricKey, { mean: number | null; sample_sd: number; standard_error: number | null; task_sd: number | null; task_min: number | null; task_max: number | null; cv: number | null }>>>;
  trends: Trends;
  sensitivity: {
    winners: Partial<Record<MetricKey, string>>;
    rankings: Partial<Record<MetricKey, string[]>>;
    rank_agreement: { metric_a: MetricKey; metric_b: MetricKey; kendall_tau: number | null; same_winner: boolean }[];
    metrics_disagree_on_winner: boolean;
    consecutive_steps: { from: string; to: string; paired: boolean; metrics: Partial<Record<MetricKey, DiffCI>> }[];
  };
  subset_stability: {
    fractions: number[];
    n_draws: number;
    seed: number;
    metrics: Partial<Record<MetricKey, {
      full_data_best: string;
      by_fraction: { fraction: number; winner_agreement: number; models: Record<string, { n: number; mean: number; p05: number; p95: number; sd: number }> }[];
    }>>;
  };
}

export interface Experiment {
  id: number;
  name: string;
  status: "pending" | "running" | "completed" | "failed";
  dataset_id: number;
  dataset_name: string | null;
  config: { case_sensitive: boolean; n_resamples: number; ci_level: number; seed: number; tasks: string[] | null };
  error: string | null;
  created_at: string;
  completed_at: string | null;
  n_samples: number | null;
  n_models: number | null;
  n_tasks: number | null;
  warning_count: number;
  sample_size_status: string | null;
  summary?: Summary;
  statistics?: Statistics;
}

export interface ToolTrace {
  tool: string;
  input: Record<string, unknown>;
  duration_ms: number;
  error: string | null;
  output_preview: string;
}

export interface Citation {
  citation: string;
  page: number;
  section: string | null;
  source: string;
  text: string;
}

export interface Grounding {
  checked: number;
  unverified: string[];
}

export interface AnalysisDoc {
  id: number;
  provider: string;
  model: string;
  content: string;
  tool_trace: ToolTrace[];
  citations: Citation[];
  grounding: Grounding | null;
  created_at: string;
}

export interface ChatMsg {
  id: number;
  role: "user" | "assistant";
  content: string;
  provider: string | null;
  tool_trace: ToolTrace[];
  citations: Citation[];
  grounding: Grounding | null;
  elapsed_ms: number | null;
  created_at: string;
}

export interface Passage {
  text: string;
  page: number;
  section: string | null;
  source: string;
  citation: string;
  similarity: number;
  score: number;
}

export interface ReportDoc {
  id: number;
  experiment_id: number;
  experiment_name: string | null;
  filename: string;
  size_bytes: number;
  includes_ai_interpretation: boolean;
  download_url: string;
  created_at: string;
}

export interface ProviderInfo {
  provider: string;
  model: string;
  note: string | null;
}
