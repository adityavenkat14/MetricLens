import { useEffect, useState } from "react";
import { api, ApiError, type SubsetResult } from "../api";
import { BandChart, CIChart } from "../components/charts";
import { Badge, Button, Card, ErrorList, Notice, Select, Status, Table, sizeLevel } from "../components/ui";
import { fmt, pct, signed } from "../lib/format";
import { usePalette } from "../lib/palette";
import { useApp } from "../state";
import type { Experiment, MetricKey } from "../types";

function useLabel() {
  const { metricDefs } = useApp();
  return (m: MetricKey) => metricDefs?.[m]?.label ?? m;
}

export function StatisticsTab({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const st = exp.statistics!;
  const pal = usePalette();
  const label = useLabel();
  const [metric, setMetric] = useState<MetricKey>("exact_match");
  const ci = st.confidence_intervals;
  const bounded = metric !== "edit_distance";
  const ss = st.sample_size;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4">
        <Select label="Metric" value={metric} onChange={(v) => setMetric(v as MetricKey)} options={s.metrics_available.map((m) => ({ value: m, label: label(m) }))} />
        <Status level={sizeLevel(ss.overall_status)}>Sample size: {ss.overall_status}</Status>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Card title={`${label(metric)}: ${Math.round(ci.ci_level * 100)}% confidence intervals`}
          subtitle={`${ci.method}, ${ci.n_resamples.toLocaleString()} resamples, seed ${ci.seed}. Overlapping intervals mean the difference may be noise.`}>
          <CIChart color={pal.metric(metric)} label={label(metric)} yDomain={bounded ? [0, 1] : [0, "auto"]}
            rows={s.models.map((m) => ({ model: m.model, n: m.n, mean: ci.models[m.model]?.[metric]?.mean ?? null, lo: ci.models[m.model]?.[metric]?.lo ?? null, hi: ci.models[m.model]?.[metric]?.hi ?? null }))} />
        </Card>
        <Card title="Change between consecutive models" subtitle="Bootstrap CI of the difference. Paired resampling is used when both models answered the same items.">
          <Table
            head={["Step", "Δ", "CI", "Distinguishable from 0?"]}
            rows={st.sensitivity.consecutive_steps.map((x) => {
              const d = x.metrics[metric];
              return [`${x.from} → ${x.to}`, d ? signed(d.diff) : "–", d ? `[${signed(d.lo)}, ${signed(d.hi)}]` : "–",
                d ? <Status level={d.excludes_zero ? "good" : "warning"}><span className="text-xs">{d.excludes_zero ? "yes" : "no"}{x.paired ? " · paired" : ""}</span></Status> : "–"];
            })}
          />
        </Card>
      </div>

      <Card title="Sample-size checks" subtitle="Resolution is the smallest non-zero accuracy the test set can show (1/n). The minimum detectable difference is for 80% power at α = 0.05.">
        <Table
          head={["Model", "n", "Exact match", "Wilson 95% CI", "± half-width", "Resolution", "Min. detectable diff.", "n for ±5 pts", "Status"]}
          rows={ss.per_model.map((r) => [r.model, r.n, fmt(r.exact_match), `${fmt(r.wilson_95[0])}–${fmt(r.wilson_95[1])}`, fmt(r.half_width),
            fmt(r.resolution, 4), fmt(r.min_detectable_difference, 2), r.required_n_for_margin.toLocaleString(),
            <Status level={sizeLevel(r.status)}><span className="text-xs">{r.status}</span></Status>])}
        />
        {ss.notes.length > 0 && <div className="mt-4 space-y-2">{ss.notes.map((n, i) => <Notice key={i} tone="warning">{n}</Notice>)}</div>}
        <details className="mt-4">
          <summary className="cursor-pointer text-sm font-medium">Per model × task cells ({ss.per_model_task.length})</summary>
          <Table className="mt-3"
            head={["Model", "Task", "n", "Exact match", "Wilson 95% CI", "0% upper bound", "Status"]}
            rows={ss.per_model_task.map((r) => [r.model, r.task, r.n, fmt(r.exact_match), `${fmt(r.wilson_95[0])}–${fmt(r.wilson_95[1])}`,
              r.zero_success_upper_bound !== null ? `≤ ${fmt(r.zero_success_upper_bound, 3)}` : "–",
              <Status level={sizeLevel(r.status)}><span className="text-xs">{r.status}</span></Status>])}
          />
        </details>
      </Card>

      <Card title="Performance variability" subtitle="Sample SD: spread across items. Task SD: spread of the per-task means (how uneven the model is across tasks).">
        <Table
          head={["Model", "Mean", "Sample SD", "Std. error", "Task SD", "Task range", "CV"]}
          rows={s.models.map((m) => {
            const v = st.variability[m.model]?.[metric];
            return [m.model, fmt(v?.mean), fmt(v?.sample_sd), fmt(v?.standard_error, 4), fmt(v?.task_sd),
              v?.task_min !== null && v?.task_min !== undefined ? `${fmt(v.task_min, 2)}–${fmt(v.task_max, 2)}` : "–", fmt(v?.cv, 2)];
          })}
        />
      </Card>

      <Card title="Metric sensitivity: rank agreement" subtitle="Kendall's τ between the model rankings produced by two metrics (1 = identical order).">
        <Table
          head={["Metric A", "Metric B", "Kendall's τ", "Same winner"]}
          rows={st.sensitivity.rank_agreement.map((a) => [label(a.metric_a), label(a.metric_b), fmt(a.kendall_tau, 2), a.same_winner ? "yes" : "no"])}
        />
      </Card>
    </div>
  );
}

export function SensitivityTab({ exp }: { exp: Experiment }) {
  const st = exp.statistics!;
  const pal = usePalette();
  const label = useLabel();
  const metrics = Object.keys(st.subset_stability.metrics) as MetricKey[];
  const [metric, setMetric] = useState<MetricKey>(metrics.includes("exact_match") ? "exact_match" : metrics[0]);
  const data = st.subset_stability.metrics[metric]!;
  const models = Object.keys(data.by_fraction[0].models);
  return (
    <div className="space-y-6">
      <Select label="Metric" value={metric} onChange={(v) => setMetric(v as MetricKey)} options={metrics.map((m) => ({ value: m, label: label(m) }))} />
      <Card title="How estimates change with the number of test items"
        subtitle={`For each share of items, ${st.subset_stability.n_draws} random subsets were drawn per model (without replacement). Line: mean estimate; band: 5th–95th percentile.`}>
        {models.length > 8 && <p className="mb-2 text-xs text-ink2">Showing the first 8 models.</p>}
        <BandChart fractions={st.subset_stability.fractions} colors={pal.series} yLabel={label(metric)}
          models={models.slice(0, 8).map((m) => ({
            model: m,
            mean: data.by_fraction.map((f) => f.models[m].mean),
            p05: data.by_fraction.map((f) => f.models[m].p05),
            p95: data.by_fraction.map((f) => f.models[m].p95),
          }))} />
      </Card>
      <Card title="Does the winner hold up on smaller test sets?" subtitle={`Share of random subsets in which the best model under ${label(metric)} is still ${data.full_data_best} (the full-data winner).`}>
        <Table head={["Share of items", "Items per model (approx.)", "Winner agreement"]}
          rows={data.by_fraction.map((f) => [pct(f.fraction, 0), Math.round(Object.values(f.models)[0].n), pct(f.winner_agreement, 0)])} />
      </Card>
      <SubsetExplorer exp={exp} />
    </div>
  );
}

function SubsetExplorer({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const label = useLabel();
  const [tasks, setTasks] = useState<string[]>(s.tasks);
  const [n, setN] = useState<string>("");
  const [seed, setSeed] = useState(0);
  const [res, setRes] = useState<SubsetResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const shown = s.metrics_available.filter((m) => m !== "brier");

  async function run(useSeed = seed) {
    setBusy(true);
    setErr(null);
    setSeed(useSeed);
    try {
      setRes(await api.subset(exp.id, { tasks, per_model_n: n ? Number(n) : null, seed: useSeed }));
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title="Subset explorer" subtitle="Re-run the summary, confidence intervals and emergence screen on a subset of the test items. The same items are kept for every model so they stay comparable.">
      <div className="flex flex-wrap items-end gap-4">
        <div>
          <div className="mb-1 text-xs text-ink2">Tasks</div>
          <div className="flex flex-wrap gap-3">{s.tasks.map((t) => (
            <label key={t} className="flex items-center gap-1.5 text-sm">
              <input type="checkbox" checked={tasks.includes(t)} onChange={(e) => setTasks((c) => e.target.checked ? [...c, t] : c.filter((x) => x !== t))} />{t}
            </label>))}</div>
        </div>
        <label className="flex flex-col gap-1 text-xs text-ink2">Items per model (blank = all)
          <input type="number" min={5} value={n} onChange={(e) => setN(e.target.value)} placeholder="e.g. 20"
            className="field w-36" />
        </label>
        <label className="flex flex-col gap-1 text-xs text-ink2">Seed
          <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)}
            className="field w-24" />
        </label>
        <Button variant="primary" onClick={() => run()} loading={busy} disabled={!tasks.length}>Analyse subset</Button>
        {res && n && <Button variant="ghost" onClick={() => run(seed + 1)} disabled={busy}>Re-draw with next seed</Button>}
      </div>
      <div className="mt-4"><ErrorList error={err} /></div>
      {res && (
        <div className="mt-4 space-y-4">
          <div className="flex flex-wrap gap-2">
            <Badge>{res.n_samples.toLocaleString()} samples</Badge>
            <Badge>{Object.values(res.per_model_n)[0]} per model</Badge>
            <Badge tone={res.trends.emergence_warnings.length ? "accent" : "neutral"}>{res.trends.emergence_warnings.length} emergence warning(s)</Badge>
            <Badge>sample size: {res.sample_size.overall_status}</Badge>
          </div>
          <Table
            head={["Model", ...shown.map((m) => label(m))]}
            rows={res.summary.models.map((r) => [r.model, ...shown.map((m) => {
              const c = res.confidence_intervals.models[r.model]?.[m];
              const full = s.models.find((x) => x.model === r.model)?.metrics[m];
              return <div>{fmt(c?.mean)} <span className="text-[11px] text-ink2">(full {fmt(full)})</span>
                <div className="text-[11px] text-ink2">[{fmt(c?.lo, 2)}, {fmt(c?.hi, 2)}]</div></div>;
            })])}
          />
          {res.trends.emergence_warnings.map((w, i) => (
            <Notice key={i} tone="warning" title={`${w.title} · ${w.scope}`}>{w.signals.join(" ")}</Notice>
          ))}
        </div>
      )}
    </Card>
  );
}

export function SamplesTab({ exp }: { exp: Experiment }) {
  const s = exp.summary!;
  const [model, setModel] = useState("");
  const [task, setTask] = useState("");
  const [onlyWrong, setOnlyWrong] = useState(false);
  const [page, setPage] = useState(0);
  const [data, setData] = useState<{ total: number; items: Record<string, string | number | null>[] } | null>(null);
  const limit = 25;
  useEffect(() => {
    api.samples(exp.id, { model, task, only_incorrect: onlyWrong || undefined, limit, offset: page * limit }).then(setData);
  }, [exp.id, model, task, onlyWrong, page]);
  useEffect(() => setPage(0), [model, task, onlyWrong]);
  return (
    <Card title="Scored samples" subtitle="Every per-sample score used in the aggregates. Dataset text is displayed as plain text."
      actions={<>
        <Select label="Model" value={model} onChange={setModel} options={[{ value: "", label: "All" }, ...s.model_order.map((m) => ({ value: m, label: m }))]} />
        <Select label="Task" value={task} onChange={setTask} options={[{ value: "", label: "All" }, ...s.tasks.map((t) => ({ value: t, label: t }))]} />
        <label className="flex items-center gap-1.5 text-xs text-ink2"><input type="checkbox" checked={onlyWrong} onChange={(e) => setOnlyWrong(e.target.checked)} />Only incorrect</label>
      </>}>
      {data && (
        <>
          <Table
            head={["Model", "Task", "Input", "Reference", "Generated", "EM", "Token acc.", "Edit dist."]}
            rows={data.items.map((r) => [r.model_name, r.task,
              <span className="line-clamp-2 max-w-[14rem]">{String(r.input)}</span>,
              <code className="text-xs">{String(r.expected_output)}</code>,
              <code className="text-xs">{String(r.generated_output)}</code>,
              Number(r.exact_match) === 1 ? "✓" : "✗", fmt(Number(r.token_accuracy), 2), Number(r.edit_distance)])}
          />
          <div className="mt-4 flex items-center justify-between text-sm text-ink2">
            <span>{data.total.toLocaleString()} samples</span>
            <div className="flex gap-2">
              <Button disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</Button>
              <Button disabled={(page + 1) * limit >= data.total} onClick={() => setPage((p) => p + 1)}>Next</Button>
            </div>
          </div>
        </>
      )}
    </Card>
  );
}
