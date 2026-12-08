import { AlertTriangle, Download } from "lucide-react";
import { useMemo, useState } from "react";
import { CIChart, GroupedBarChart, ModelLineChart } from "../components/charts";
import {
  Badge, Button, Card, Chip, NeedExperiment, Notice, PageHeader, Select, Spinner, Table, Tabs,
} from "../components/ui";
import { BOUNDED, fmt, modelSize, pct } from "../lib/format";
import { usePalette } from "../lib/palette";
import { useApp, useSelectedExperiment } from "../state";
import type { EmergenceWarning, Experiment, MetricKey } from "../types";
import { SamplesTab, SensitivityTab, StatisticsTab } from "./CompareStats";

type Tab = "overview" | "scaling" | "tasks" | "edit" | "stats" | "sensitivity" | "samples";

export default function Compare() {
  const { exp, loading, error } = useSelectedExperiment();
  const [tab, setTab] = useState<Tab>("overview");
  if (loading) return <Spinner />;
  if (error) return <Notice tone="error" title={error} />;
  if (!exp?.summary || !exp.statistics) return (<><PageHeader title="Compare Models" /><NeedExperiment /></>);
  return (
    <>
      <PageHeader
        eyebrow="Evaluate"
        title="Compare Models"
        description={<>Experiment <span className="font-medium text-ink">#{exp.id} · {exp.name}</span> · {exp.summary.n_samples.toLocaleString()} samples · models ordered by {exp.statistics.trends.x_axis}</>}
        actions={<a href={`/api/experiments/${exp.id}/export.csv`}><Button><Download className="size-4" /> Per-sample CSV</Button></a>}
      />
      <WarningBanner warnings={exp.statistics.trends.emergence_warnings} onOpen={() => setTab("scaling")} />
      <Tabs<Tab> value={tab} onChange={setTab} tabs={[
        { id: "overview", label: "Overview" },
        { id: "scaling", label: "Scaling trends" },
        { id: "tasks", label: "By task" },
        { id: "edit", label: "Edit distance" },
        { id: "stats", label: "Statistics" },
        { id: "sensitivity", label: "Sample-size sensitivity" },
        { id: "samples", label: "Samples" },
      ]} />
      {tab === "overview" && <Overview exp={exp} />}
      {tab === "scaling" && <Scaling exp={exp} />}
      {tab === "tasks" && <ByTask exp={exp} />}
      {tab === "edit" && <EditDistance exp={exp} />}
      {tab === "stats" && <StatisticsTab exp={exp} />}
      {tab === "sensitivity" && <SensitivityTab exp={exp} />}
      {tab === "samples" && <SamplesTab exp={exp} />}
    </>
  );
}

function WarningBanner({ warnings, onOpen }: { warnings: EmergenceWarning[]; onOpen: () => void }) {
  if (!warnings.length) return null;
  return (
    <div className="relative mb-6 flex flex-wrap items-center gap-3 overflow-hidden rounded-xl border border-warn/30 bg-warn/[0.07] px-4 py-3 text-sm">
      <span aria-hidden className="absolute inset-y-0 left-0 w-[3px] bg-warn" />
      <span className="grid size-8 place-items-center rounded-lg bg-warn/15 text-warn"><AlertTriangle className="size-4" /></span>
      <span className="min-w-0 flex-1 text-ink2"><b className="font-semibold text-ink">Potential Metric-Induced Emergence</b> flagged in {warnings.length} scope(s): {warnings.map((w) => w.scope).join(", ")}.</span>
      <Button variant="secondary" onClick={onOpen}>See scaling trends</Button>
    </div>
  );
}

function useMetricLabels() {
  const { metricDefs } = useApp();
  return (m: MetricKey) => metricDefs?.[m]?.label ?? m;
}

function Overview({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const st = exp.statistics!;
  const pal = usePalette();
  const label = useMetricLabels();
  const bounded = s.metrics_available.filter((m) => BOUNDED.includes(m) && m !== "brier");
  const [selected, setSelected] = useState<MetricKey[]>(bounded.filter((m) => m !== "sample_correct"));
  const toggle = (m: MetricKey) => setSelected((cur) => cur.includes(m) ? cur.filter((x) => x !== m) : [...cur, m]);
  const ci = st.confidence_intervals.models;
  const rows = s.models.map((r) => ({ model: r.model, ...Object.fromEntries(selected.map((m) => [m, r.metrics[m] ?? null])) }));
  const cmpSeries = s.has_model_size ? ["exact_match", "token_accuracy"] as MetricKey[] : [];

  return (
    <div className="space-y-6">
      <Card title="Model performance" subtitle="Choose the metrics to compare. All shown metrics are on a 0–1 scale, higher is better."
        actions={<div className="flex flex-wrap gap-1.5">{bounded.map((m) =>
          <Chip key={m} active={selected.includes(m)} onClick={() => toggle(m)} color={pal.metric(m)}>{label(m)}</Chip>)}</div>}>
        {selected.length === 0 ? <p className="text-sm text-ink2">Select at least one metric.</p> : (
          <GroupedBarChart rows={rows} series={selected.map((m) => ({ key: m, label: label(m), color: pal.metric(m) }))}
            categoryKey="model" yDomain={[0, 1]} height={320} yLabel="Score (0–1)" xLabel="Model" />
        )}
      </Card>

      {cmpSeries.length > 0 && (
        <Card title="Exact Match vs Token-Level Accuracy" subtitle="Same outputs, two metrics. All-or-nothing scoring stays low until every token is right; per-token scoring shows partial progress.">
          <ModelLineChart hasSize rows={s.models.map((r) => ({ model: r.model, size: r.model_size, exact_match: r.metrics.exact_match ?? null, token_accuracy: r.metrics.token_accuracy ?? null }))}
            series={cmpSeries.map((m) => ({ key: m, label: label(m), color: pal.metric(m) }))} yLabel="Score (0–1)" />
        </Card>
      )}

      <Card title="Results table" subtitle={`Means with ${Math.round(st.confidence_intervals.ci_level * 100)}% bootstrap confidence intervals (${st.confidence_intervals.n_resamples.toLocaleString()} resamples). ★ = best under that metric.`}>
        <Table
          head={["Model", "Size", "n", ...s.metrics_available.map((m) => label(m))]}
          rows={s.models.map((r) => [
            <span className="font-medium">{r.model}</span>, modelSize(r.model_size), r.n,
            ...s.metrics_available.map((m) => {
              const c = ci[r.model]?.[m];
              const best = s.best_by_metric[m]?.model === r.model;
              return (
                <div>
                  <span className={best ? "font-semibold" : ""}>{fmt(r.metrics[m])}{best && " ★"}</span>
                  {c && <div className="text-[11px] text-ink2">[{fmt(c.lo)}, {fmt(c.hi)}]</div>}
                </div>
              );
            }),
          ])}
        />
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <Notice title={st.sensitivity.metrics_disagree_on_winner ? "Metrics disagree on the best model" : "All metrics agree on the best model"}>
            {Object.entries(st.sensitivity.winners).map(([m, w]) => `${label(m as MetricKey)}: ${w}`).join(" · ")}
          </Notice>
          <Notice title="Rank agreement (Kendall's τ)">
            {st.sensitivity.rank_agreement.filter((a) => a.kendall_tau !== null).slice(0, 4)
              .map((a) => `${label(a.metric_a)} vs ${label(a.metric_b)}: ${fmt(a.kendall_tau, 2)}`).join(" · ") || "Needs at least 3 models."}
          </Notice>
        </div>
      </Card>
    </div>
  );
}

function Scaling({ exp }: { exp: Experiment }) {
  const st = exp.statistics!;
  const s = exp.summary!;
  const pal = usePalette();
  const label = useMetricLabels();
  const scopes = st.trends.scopes.map((x) => x.scope);
  const [scope, setScope] = useState(scopes[0]);
  const lineMetrics = s.metrics_available.filter((m) => BOUNDED.includes(m) && m !== "brier");
  const [selected, setSelected] = useState<MetricKey[]>(["exact_match", "token_accuracy"].filter((m) => lineMetrics.includes(m as MetricKey)) as MetricKey[]);
  const data = st.trends.scopes.find((x) => x.scope === scope)!;
  const sizes = Object.fromEntries(s.models.map((m) => [m.model, m.model_size]));
  const warnings = st.trends.emergence_warnings.filter((w) => w.scope === scope);
  const emShape = data.shapes.exact_match;
  const highlight = warnings.length && emShape?.max_step_between
    ? [data.models[emShape.max_step_between[0]], data.models[emShape.max_step_between[1]]] as [string, string] : null;

  const rows = data.models.map((m, i) => ({
    model: m, size: sizes[m],
    ...Object.fromEntries(lineMetrics.map((k) => [k, data.shapes[k]?.values[i] ?? null])),
  }));
  // Rescale each metric between its own lowest (0) and highest (1) value. For a curve that only rises this
  // equals "share of total gain"; for one that rises then falls (common in real data) it stays on the 0–1 scale.
  const rescaled = Object.fromEntries(lineMetrics.map((k) => {
    const v = data.shapes[k]?.values ?? [];
    const lo = Math.min(...v), hi = Math.max(...v);
    return [k, v.map((x) => (hi - lo > 1e-12 ? (x - lo) / (hi - lo) : 0))];
  }));
  const normRows = data.models.map((m, i) => ({
    model: m, size: sizes[m],
    ...Object.fromEntries(lineMetrics.map((k) => [k, rescaled[k]?.[i] ?? null])),
  }));
  // Edit similarity usually tracks token accuracy closely; dash it so neither line hides the other.
  const series = selected.map((m) => ({ key: m, label: label(m), color: pal.metric(m), dashed: m === "edit_similarity" }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <Select label="Scope" value={scope} onChange={setScope} options={scopes.map((x) => ({ value: x, label: x }))} />
        <div className="flex flex-wrap gap-1.5">{lineMetrics.map((m) =>
          <Chip key={m} active={selected.includes(m)} color={pal.metric(m)}
            onClick={() => setSelected((c) => c.includes(m) ? c.filter((x) => x !== m) : [...c, m])}>{label(m)}</Chip>)}</div>
      </div>
      {!st.trends.has_model_size && (
        <Notice title="No numeric model sizes">Models are shown in file order. Spacing between versions is unknown, so no scaling relationship is assumed.</Notice>
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Card title={`Performance across ${st.trends.has_model_size ? "model size" : "model versions"}`}
          subtitle={highlight ? `Shaded: the largest exact-match step (${highlight[0]} → ${highlight[1]}).` : "Metric values per model."}>
          <ModelLineChart hasSize={st.trends.has_model_size} rows={rows} series={series} highlight={highlight} yLabel="Score (0–1)" />
        </Card>
        <Card title="Shape of each curve (rescaled 0–1)" subtitle="Each metric rescaled between its lowest value (0) and highest value (1). A curve that hugs 0 then jumps is abrupt; a straight diagonal is gradual; a peak before the last model means performance fell again.">
          <ModelLineChart hasSize={st.trends.has_model_size} rows={normRows} series={series} yDomain={[-0.1, 1.1]} yLabel="Rescaled value" />
        </Card>
      </div>

      {warnings.length > 0 ? warnings.map((w, i) => (
        <div key={i} className="relative overflow-hidden rounded-2xl border border-warn/30 bg-warn/[0.06] p-5 sm:p-6">
          <span aria-hidden className="absolute inset-y-0 left-0 w-[3px] bg-warn" />
          <div className="flex flex-wrap items-center gap-2">
            <span className="grid size-7 place-items-center rounded-lg bg-warn/15 text-warn"><AlertTriangle className="size-4" /></span>
            <span className="font-semibold">{w.title}</span>
            <Badge>{w.severity} · {w.scope}</Badge>
          </div>
          <p className="mt-2 text-sm">{w.message}</p>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-ink2">{w.signals.map((x, j) => <li key={j}>{x}</li>)}</ul>
          {w.also_affects.length > 0 && <p className="mt-2 text-xs text-ink2">The same pattern appears for: {w.also_affects.map(label).join(", ")}.</p>}
        </div>
      )) : <Notice title="No Potential Metric-Induced Emergence warning for this scope">The all-or-nothing and partial-credit metrics change in a similar way across models here.</Notice>}

      <Card title="Trend shapes" subtitle={`Heuristic: "abrupt" if one step carries ≥ ${pct(st.trends.thresholds.abrupt_step_share, 0)} of the total gain, "gradual" if no step carries more than ${pct(st.trends.thresholds.gradual_step_share, 0)}. Needs at least ${st.trends.thresholds.min_models} models.`}>
        <Table
          head={["Metric", "Shape", "Largest single step", "Net change", "Monotonic", st.trends.has_model_size ? "R² vs log size" : "R² vs order"]}
          rows={Object.values(data.shapes).map((v) => [
            label(v.metric), <Badge tone={v.shape === "abrupt" ? "accent" : "neutral"}>{v.shape}</Badge>,
            `${pct(v.max_step_share, 0)}${v.max_step_between ? ` (${data.models[v.max_step_between[0]]} → ${data.models[v.max_step_between[1]]})` : ""}`,
            fmt(v.net_change), v.monotonic ? "yes" : "no", fmt(v.r2_vs_x, 2),
          ])}
        />
        <p className="mt-3 text-xs text-ink2">A warning is a screening signal that the choice of metric may contribute to an apparent jump. It does not prove or disprove emergence.</p>
      </Card>
    </div>
  );
}

function ByTask({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const st = exp.statistics!;
  const pal = usePalette();
  const label = useMetricLabels();
  const [metric, setMetric] = useState<MetricKey>("exact_match");
  const rows = useMemo(() => s.models.map((m) => ({
    model: m.model, size: m.model_size,
    ...Object.fromEntries(s.tasks.map((t) => [t, s.by_task.find((r) => r.task === t && r.model === m.model)?.metrics[metric] ?? null])),
  })), [s, metric]);
  const series = s.tasks.slice(0, 8).map((t, i) => ({ key: t, label: t, color: pal.series[i] }));
  const bounded = metric !== "edit_distance";
  return (
    <div className="space-y-6">
      <Select label="Metric" value={metric} onChange={(v) => setMetric(v as MetricKey)}
        options={s.metrics_available.map((m) => ({ value: m, label: label(m) }))} />
      {s.tasks.length > 8 && <Notice title="Showing the first 8 tasks">Charts show at most eight series; all tasks are in the table.</Notice>}
      <Card title={`${label(metric)} by task`} subtitle="One line per task.">
        {s.has_model_size
          ? <ModelLineChart hasSize rows={rows} series={series} yDomain={bounded ? [0, 1] : [0, "auto"]} yLabel={label(metric)} />
          : <GroupedBarChart rows={rows} series={series} categoryKey="model" yDomain={bounded ? [0, 1] : [0, "auto"]} yLabel={label(metric)} xLabel="Model" />}
      </Card>
      <Card title="Per-task values" subtitle="Bracketed: bootstrap confidence interval for the cell.">
        <Table
          head={["Task", ...s.models.map((m) => m.model)]}
          rows={s.tasks.map((t) => [t, ...s.models.map((m) => {
            const c = st.confidence_intervals.by_task.find((r) => r.task === t && r.model === m.model)?.metrics[metric];
            return c ? <div>{fmt(c.mean)}<div className="text-[11px] text-ink2">[{fmt(c.lo, 2)}, {fmt(c.hi, 2)}] n={c.n}</div></div> : "–";
          })])}
        />
      </Card>
    </div>
  );
}

function EditDistance({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const st = exp.statistics!;
  const pal = usePalette();
  const rows = s.models.map((m) => ({
    model: m.model,
    ...Object.fromEntries(s.tasks.map((t) => [t, s.by_task.find((r) => r.task === t && r.model === m.model)?.metrics.edit_distance ?? null])),
  }));
  const ci = st.confidence_intervals.models;
  return (
    <div className="space-y-6">
      <Card title="Average token edit distance by model" subtitle="Number of token insertions, deletions and substitutions needed to reach the reference. Lower is better; compare within a task, where answer lengths are similar.">
        <GroupedBarChart rows={rows} series={s.tasks.slice(0, 8).map((t, i) => ({ key: t, label: t, color: pal.series[i] }))} categoryKey="model" yDomain={[0, "auto"]} yLabel="Edit distance (tokens)" xLabel="Model" />
      </Card>
      <Card title="Overall edit distance with confidence intervals">
        <CIChart color={pal.metric("edit_distance")} label="Edit distance" yDomain={[0, "auto"]}
          rows={s.models.map((m) => ({ model: m.model, n: m.n, mean: ci[m.model]?.edit_distance?.mean ?? null, lo: ci[m.model]?.edit_distance?.lo ?? null, hi: ci[m.model]?.edit_distance?.hi ?? null }))} />
      </Card>
    </div>
  );
}
