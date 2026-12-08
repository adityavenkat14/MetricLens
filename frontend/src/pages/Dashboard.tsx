import { Activity, ArrowRight, Boxes, Database, LineChart as LineIcon, ListChecks, Scale, ShieldCheck, Sparkles, Trophy, Users } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, ApiError, type DashboardData } from "../api";
import { GroupedBarChart, ModelLineChart } from "../components/charts";
import {
  Badge, Button, Card, Empty, ErrorList, PageHeader, Select, Spinner, StatTile, Status, StatusPill, Table, cx, sizeLevel,
  type StatusLevel,
} from "../components/ui";
import { fmt, METRIC_ORDER, modelSize, when } from "../lib/format";
import { usePalette } from "../lib/palette";
import { useApp } from "../state";
import type { MetricKey } from "../types";

function CheckRow({ level, icon, title, value, detail }: {
  level: StatusLevel; icon: ReactNode; title: string; value: ReactNode; detail: string;
}) {
  const color = { good: "var(--color-good)", warning: "var(--color-warn)", critical: "var(--color-bad)", info: "var(--color-accent2)" }[level];
  return (
    <li className="flex gap-3 rounded-xl border border-line bg-raised/50 p-3 transition hover:border-line-strong">
      <span className="grid size-9 shrink-0 place-items-center rounded-lg"
        style={{ color, background: `color-mix(in srgb, ${color} 13%, transparent)` }}>{icon}</span>
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
          <span className="text-sm font-medium text-ink">{title}</span>
          <Status level={level}><span className="text-xs">{value}</span></Status>
        </div>
        <p className="mt-0.5 text-xs leading-relaxed text-ink2">{detail}</p>
      </div>
    </li>
  );
}

export default function Dashboard() {
  const { experimentId, setExperimentId, refreshExperiments, metricDefs } = useApp();
  const [metric, setMetric] = useState<MetricKey>("exact_match");
  const [data, setData] = useState<DashboardData | null>(null);
  const [err, setErr] = useState<{ message: string; errors?: string[] } | null>(null);
  const [quickStarting, setQuickStarting] = useState(false);
  const pal = usePalette();
  const nav = useNavigate();

  useEffect(() => {
    api.dashboard(metric, experimentId ?? undefined).then(setData).catch((e: ApiError) => setErr(e));
  }, [metric, experimentId]);

  async function quickStart() {
    setQuickStarting(true);
    setErr(null);
    try {
      const ds = await api.loadDemo();
      const exp = await api.runExperiment({ dataset_id: ds.id, name: "Demo evaluation", config: {} });
      await refreshExperiments();
      setExperimentId(exp.id);
      nav("/compare");
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setQuickStarting(false);
    }
  }

  if (!data) return err ? <ErrorList error={err} /> : <Spinner />;
  const cur = data.current;
  const defs = metricDefs;
  const metricOptions = (cur?.metrics_available ?? METRIC_ORDER).map((m) => ({ value: m, label: defs?.[m]?.label ?? m }));
  const lowerBetter = defs?.[metric]?.direction === "lower";
  const metricLabel = defs?.[metric]?.label ?? metric;
  const metricShort = defs?.[metric]?.short ?? metric;

  return (
    <>
      <PageHeader
        eyebrow="Overview"
        title="Evaluation dashboard"
        description={cur ? (
          <span className="flex flex-wrap items-center gap-2">
            <span>Experiment <span className="font-medium text-ink">#{cur.experiment.id} · {cur.experiment.name}</span></span>
            {cur.experiment.dataset_name && <Badge>dataset: {cur.experiment.dataset_name}</Badge>}
            <Badge>{when(cur.experiment.completed_at ?? cur.experiment.created_at)}</Badge>
          </span>
        ) : "Evaluate model outputs under several metrics, see where the metrics disagree, and check how much the sample size limits your conclusions."}
        actions={cur && <Select label="Metric" value={metric} onChange={(v) => setMetric(v as MetricKey)} options={metricOptions} />}
      />
      <ErrorList error={err} />

      {!cur ? (
        <Empty
          title="Start with the built-in demo"
          action={
            <div className="flex flex-wrap justify-center gap-2">
              <Button variant="primary" onClick={quickStart} loading={quickStarting}><Sparkles className="size-4" /> Load demo and evaluate</Button>
              <Link to="/upload"><Button>Upload your own CSV</Button></Link>
            </div>
          }
        >
          The demo is a simulated family of six models on three tasks. It goes through exactly the same validation,
          scoring and statistics pipeline as an uploaded file.
        </Empty>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-3 sm:gap-4 xl:grid-cols-4">
            <StatTile label="Models evaluated" value={cur.experiment.n_models} icon={<Boxes className="size-[18px]" />} tone="var(--color-accent)"
              hint={cur.models.some((m) => m.model_size) ? "with numeric sizes" : "compared as versions"} />
            <StatTile label="Test samples" value={cur.experiment.n_samples?.toLocaleString()} icon={<Database className="size-[18px]" />} tone="var(--color-accent2)"
              hint={`${Math.round((cur.experiment.n_samples ?? 0) / Math.max(cur.experiment.n_models ?? 1, 1)).toLocaleString()} per model`} />
            <StatTile label="Evaluation tasks" value={cur.experiment.n_tasks} icon={<ListChecks className="size-[18px]" />} tone="var(--color-accent3)"
              hint={`${cur.metrics_available.length} metrics computed`} />
            <StatTile label={`Best by ${metricShort}`} icon={<Trophy className="size-[18px]" />} tone="var(--color-accent4)"
              value={<span className="text-lg sm:text-[22px]">{cur.best_model?.model ?? "–"}</span>}
              hint={cur.best_model ? <><span className="tabular font-medium text-ink">{fmt(cur.best_model.value)}</span> · {lowerBetter ? "lower" : "higher"} is better</> : undefined} />
          </div>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
            <Card
              icon={<LineIcon className="size-4" />}
              title={`${metricLabel} by model`}
              subtitle={defs?.[metric]?.definition}
              actions={<Link to="/compare"><Button variant="secondary">Compare models <ArrowRight className="size-3.5" /></Button></Link>}
            >
              {cur.models.every((m) => m.model_size) ? (
                <ModelLineChart
                  hasSize
                  rows={cur.models.map((m) => ({ model: m.model, size: m.model_size, value: m.value }))}
                  series={[{ key: "value", label: metricLabel, color: pal.metric(metric) }]}
                  yDomain={metric === "edit_distance" ? [0, "auto"] : [0, 1]}
                  yLabel={metricShort}
                  height={300}
                />
              ) : (
                <GroupedBarChart
                  rows={cur.models.map((m) => ({ model: m.model, value: m.value }))}
                  series={[{ key: "value", label: metricLabel, color: pal.metric(metric) }]}
                  categoryKey="model"
                  yDomain={metric === "edit_distance" ? [0, "auto"] : [0, 1]}
                  yLabel={metricShort}
                  xLabel="Model"
                  height={300}
                />
              )}
            </Card>

            <Card icon={<Activity className="size-4" />} title="Evaluation status" subtitle="Screening checks from the statistics stage.">
              <div className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-line bg-[linear-gradient(135deg,color-mix(in_srgb,var(--color-accent)_10%,transparent),transparent)] p-4">
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-[0.1em] text-ink3">Overall</div>
                  <div className="mt-1 text-base font-semibold text-ink">{cur.status.level === "ok" ? "No issues flagged" : "Needs attention"}</div>
                </div>
                <StatusPill level={cur.status.level === "ok" ? "good" : "warning"}>{cur.status.level === "ok" ? "Healthy" : "Review"}</StatusPill>
              </div>
              <ul className="space-y-2.5">
                <CheckRow level={cur.status.emergence_warnings ? "warning" : "good"} icon={<ShieldCheck className="size-4" />}
                  title="Emergence screen" value={`${cur.status.emergence_warnings} warning(s)`}
                  detail="Flags scopes where all-or-nothing metrics jump while partial-credit metrics change smoothly." />
                <CheckRow level={sizeLevel(cur.status.sample_size)} icon={<Users className="size-4" />}
                  title="Sample size" value={cur.status.sample_size}
                  detail="Whether the test set is large enough to resolve differences between models." />
                <CheckRow level={cur.status.metrics_disagree_on_winner ? "warning" : "good"} icon={<Scale className="size-4" />}
                  title="Metric agreement" value={cur.status.metrics_disagree_on_winner ? "disagree" : "agree"}
                  detail={cur.status.metrics_disagree_on_winner ? "Different metrics pick different best models." : "Every metric picks the same best model."} />
              </ul>
              <Link to="/compare" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-accent hover:underline">
                Open model comparison <ArrowRight className="size-3.5" />
              </Link>
            </Card>
          </div>

          <Card title="Results by model" subtitle={`${metricLabel} per model, with the number of scored samples.`}>
            <Table
              head={["Model", "Size", "Samples", metricShort]}
              rows={cur.models.map((m) => [
                <span className={cx("font-medium", cur.best_model?.model === m.model && "text-accent")}>
                  {m.model}{cur.best_model?.model === m.model && <span className="ml-2"><Badge tone="accent">best</Badge></span>}
                </span>,
                <span className="text-ink2">{modelSize(m.model_size)}</span>, m.n.toLocaleString(),
                <ValueBar value={m.value} max={metric === "edit_distance" ? Math.max(...cur.models.map((x) => x.value ?? 0), 1e-9) : 1} color={pal.metric(metric)} />,
              ])}
            />
          </Card>

          <Card title="Recent experiments" subtitle="Select one to make it the active experiment across the app.">
            <Table
              head={["Experiment", "Dataset", "Models", "Samples", "Warnings", "Sample size", "Status", "Created"]}
              rows={data.recent_experiments.map((e) => [
                <button className={cx("text-left font-medium transition", e.id === cur.experiment.id ? "text-accent" : "text-ink hover:text-accent")}
                  onClick={() => e.status === "completed" && setExperimentId(e.id)}>
                  #{e.id} {e.name}{e.id === cur.experiment.id && <span className="ml-2"><Badge tone="accent">active</Badge></span>}
                </button>,
                <span className="text-ink2">{e.dataset_name ?? "–"}</span>,
                e.n_models ?? "–",
                e.n_samples?.toLocaleString() ?? "–",
                e.warning_count,
                e.sample_size_status ? <Status level={sizeLevel(e.sample_size_status)}><span className="text-xs font-normal">{e.sample_size_status}</span></Status> : "–",
                <Status level={e.status === "completed" ? "good" : e.status === "failed" ? "critical" : "info"}>
                  <span className="text-xs font-normal">{e.status}</span></Status>,
                <span className="text-ink2">{when(e.created_at)}</span>,
              ])}
            />
          </Card>
        </div>
      )}
    </>
  );
}

/** Value with a thin inline bar (length = value / max). The number stays the primary read. */
function ValueBar({ value, max, color }: { value: number | null; max: number; color: string }) {
  const w = value === null ? 0 : Math.max(0, Math.min(1, value / max));
  return (
    <div className="flex items-center gap-3">
      <span className="tabular w-14 font-medium">{fmt(value)}</span>
      <span className="hidden h-1.5 w-32 overflow-hidden rounded-full bg-ink/8 sm:block">
        <span className="block h-full rounded-full" style={{ width: `${w * 100}%`, background: color }} />
      </span>
    </div>
  );
}
