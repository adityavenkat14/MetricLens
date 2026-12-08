import type { MetricKey } from "../types";

export const METRIC_ORDER: MetricKey[] = ["exact_match", "sample_correct", "token_accuracy", "edit_similarity", "edit_distance", "brier"];
export const BOUNDED: MetricKey[] = ["exact_match", "sample_correct", "token_accuracy", "edit_similarity", "brier"];

export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return v.toFixed(digits);
}

export function pct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return `${(v * 100).toFixed(digits)}%`;
}

export function signed(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined) return "–";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
}

export function modelSize(v: number | null | undefined): string {
  if (!v) return "–";
  const units: [string, number][] = [["T", 1e12], ["B", 1e9], ["M", 1e6], ["K", 1e3]];
  for (const [u, d] of units) if (v >= d) return `${+(v / d).toPrecision(3)}${u}`;
  return String(v);
}

export function when(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function bytes(n: number): string {
  if (n > 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  return `${Math.round(n / 1e3)} KB`;
}
