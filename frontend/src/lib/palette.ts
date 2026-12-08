import { useApp } from "../state";
import type { MetricKey } from "../types";

// Categorical palette, fixed slot order: violet, cyan, blue, pink, green, magenta, orange, teal.
// Light and dark are separate step choices, each validated (dataviz validate_palette.js) against its own chart
// surface: lightness band, chroma floor, adjacent-pair CVD separation >= 8, normal-vision floor >= 15, contrast >= 3:1.
const LIGHT = ["#6d4fe0", "#0891a8", "#2563eb", "#d0467f", "#15803d", "#b13fc4", "#e0612a", "#0f9b7a"];
const DARK = ["#9d7cf5", "#14a8bc", "#4d74f0", "#e46aa8", "#3aa856", "#c45ad6", "#e8743c", "#1fae8c"];

// Each metric keeps the same colour everywhere (colour follows the entity, never its rank).
const METRIC_SLOT: Record<MetricKey, number> = {
  exact_match: 0, token_accuracy: 1, edit_similarity: 2, sample_correct: 3, edit_distance: 4, brier: 5,
};

export function usePalette() {
  const { dark } = useApp();
  const series = dark ? DARK : LIGHT;
  return {
    series,
    metric: (m: MetricKey) => series[METRIC_SLOT[m]],
    ink: dark ? "#e6e9f4" : "#121628",
    ink2: dark ? "#949db8" : "#5b6480",
    grid: dark ? "#263049" : "#e5e8f1",
    axis: dark ? "#323c5a" : "#cfd4e3",
    surface: dark ? "#111727" : "#ffffff",
    highlight: dark ? "#e0a43a" : "#f2a600",
    status: { good: "#0aac23", warning: "#fbb315", serious: "#f18a59", critical: "#dc3c3d" },
  };
}
