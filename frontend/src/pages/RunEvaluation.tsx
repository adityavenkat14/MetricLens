import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { Badge, Button, Card, Empty, ErrorList, Notice, PageHeader, Select, Status, Table, sizeLevel } from "../components/ui";
import { fmt, METRIC_ORDER } from "../lib/format";
import { useApp } from "../state";
import type { Dataset, Experiment } from "../types";

export default function RunEvaluation() {
  const [params] = useSearchParams();
  const { refreshExperiments, setExperimentId, metricDefs } = useApp();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<number | null>(params.get("dataset") ? Number(params.get("dataset")) : null);
  const [ds, setDs] = useState<Dataset | null>(null);
  const [tasks, setTasks] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [resamples, setResamples] = useState(2000);
  const [ciLevel, setCiLevel] = useState(0.95);
  const [seed, setSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const [result, setResult] = useState<Experiment | null>(null);
  const nav = useNavigate();

  useEffect(() => {
    api.datasets().then((list) => {
      setDatasets(list);
      setDatasetId((cur) => cur ?? list[0]?.id ?? null);
    });
  }, []);
  useEffect(() => {
    if (!datasetId) return;
    api.dataset(datasetId).then((d) => {
      setDs(d);
      setTasks(d.tasks ?? []);
      setName(`${d.name} evaluation`);
    }).catch((e: ApiError) => setErr(e));
  }, [datasetId]);

  async function run() {
    if (!ds) return;
    setRunning(true);
    setErr(null);
    setResult(null);
    try {
      const allTasks = (ds.tasks ?? []).length === tasks.length;
      const exp = await api.runExperiment({
        dataset_id: ds.id, name,
        config: { case_sensitive: caseSensitive, n_resamples: resamples, ci_level: ciLevel, seed, tasks: allTasks ? null : tasks },
      });
      setResult(exp);
      await refreshExperiments();
      setExperimentId(exp.id);
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setRunning(false);
    }
  }

  if (!datasets.length) {
    return (
      <>
        <PageHeader title="Run Evaluation" />
        <Empty title="No dataset yet" action={<Link to="/upload"><Button variant="primary">Upload or load the demo</Button></Link>} />
      </>
    );
  }

  return (
    <>
      <PageHeader eyebrow="Evaluate" title="Run Evaluation"
        description="Scores every answer with all metrics, then runs the statistical analysis: bootstrap confidence intervals, sample-size checks, trend shapes and the emergence screen." />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_400px]">
        <div className="space-y-6">
          <Card title="Configuration" subtitle="Choose the data and the statistical settings for this run.">
            <div className="grid gap-4 sm:grid-cols-2">
              <Select className="flex-col !items-stretch gap-1.5" label="Dataset" value={String(datasetId ?? "")} onChange={(v) => setDatasetId(Number(v))}
                options={datasets.map((d) => ({ value: String(d.id), label: `#${d.id} ${d.name}` }))} />
              <label className="label flex flex-col gap-1.5">
                Experiment name
                <input value={name} maxLength={200} onChange={(e) => setName(e.target.value)}
                  className="field" />
              </label>
              <label className="label flex flex-col gap-1.5">
                Bootstrap resamples ({resamples.toLocaleString()})
                <input type="range" min={200} max={10000} step={200} value={resamples} onChange={(e) => setResamples(Number(e.target.value))} />
              </label>
              <Select className="flex-col !items-stretch gap-1.5" label="Confidence level" value={String(ciLevel)} onChange={(v) => setCiLevel(Number(v))}
                options={[0.8, 0.9, 0.95, 0.99].map((v) => ({ value: String(v), label: `${v * 100}%` }))} />
              <label className="label flex flex-col gap-1.5">
                Random seed
                <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  className="field" />
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 self-end rounded-[10px] border border-line bg-raised px-3 py-2 text-sm transition hover:border-line-strong">
                <input type="checkbox" checked={caseSensitive} onChange={(e) => setCaseSensitive(e.target.checked)} />
                Case-sensitive matching
              </label>
            </div>
            {ds && (
              <div className="mt-5 border-t border-line pt-4">
                <div className="label mb-2.5">Tasks to include</div>
                <div className="flex flex-wrap gap-3">
                  {(ds.tasks ?? []).map((t) => (
                    <label key={t} className="flex cursor-pointer items-center gap-2 rounded-full border border-line bg-raised px-3 py-1.5 text-sm transition hover:border-line-strong">
                      <input type="checkbox" checked={tasks.includes(t)}
                        onChange={(e) => setTasks((cur) => e.target.checked ? [...cur, t] : cur.filter((x) => x !== t))} />
                      {t}
                    </label>
                  ))}
                </div>
                <div className="mt-3 flex flex-wrap gap-2 text-xs">
                  <Badge>{ds.n_rows.toLocaleString()} rows</Badge>
                  <Badge>{ds.n_models} models</Badge>
                  <Badge tone={ds.has_model_size ? "accent" : "neutral"}>{ds.has_model_size ? "model sizes" : "no model sizes"}</Badge>
                  <Badge tone={ds.has_probability ? "accent" : "neutral"}>{ds.has_probability ? "Brier available" : "no probabilities"}</Badge>
                </div>
              </div>
            )}
            <div className="mt-5 flex gap-2">
              <Button variant="primary" onClick={run} loading={running} disabled={!ds || tasks.length === 0}>
                {running ? "Evaluating…" : "Run evaluation"}
              </Button>
            </div>
          </Card>

          <ErrorList error={err} />

          {result?.summary && result.statistics && (
            <Card title={`Evaluation #${result.id} completed`} subtitle={`${result.summary.n_samples.toLocaleString()} samples scored`}
              actions={<>
                <Button onClick={() => nav("/compare")}>Compare models</Button>
                <Button variant="primary" onClick={() => nav("/analysis")}>AI analysis</Button>
              </>}>
              <div className="mb-4 flex flex-wrap gap-x-6 gap-y-2">
                <Status level={result.statistics.trends.emergence_warnings.length ? "warning" : "good"}>
                  {result.statistics.trends.emergence_warnings.length} Potential Metric-Induced Emergence warning(s)
                </Status>
                <Status level={sizeLevel(result.statistics.sample_size.overall_status)}>
                  Sample size: {result.statistics.sample_size.overall_status}
                </Status>
              </div>
              <Table
                head={["Model", ...result.summary.metrics_available.map((m) => metricDefs?.[m]?.short ?? m)]}
                rows={result.summary.models.map((r) => [r.model, ...result.summary!.metrics_available.map((m) => fmt(r.metrics[m]))])}
              />
            </Card>
          )}
        </div>

        <Card title="Metric definitions" subtitle="What each metric measures and why it matters." className="lg:sticky lg:top-24 lg:self-start">
          <ul className="space-y-4">
            {METRIC_ORDER.map((m) => metricDefs?.[m] && (
              <li key={m} className="border-b border-line/60 pb-4 last:border-0 last:pb-0">
                <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
                  {metricDefs[m].label}
                  <Badge>{metricDefs[m].direction} is better</Badge>
                  <Badge tone={metricDefs[m].kind === "discontinuous" ? "accent" : "neutral"}>{metricDefs[m].kind === "discontinuous" ? "all-or-nothing" : "partial credit"}</Badge>
                </div>
                <p className="mt-1 text-xs leading-relaxed text-ink2">{metricDefs[m].definition}</p>
                <p className="mt-1 text-xs leading-relaxed text-ink2"><em>{metricDefs[m].why}</em></p>
              </li>
            ))}
          </ul>
          <div className="mt-4">
            <Notice title="Token alignment">
              Tokens are single digits, runs of letters, or single punctuation marks (lower-cased). Generated and reference
              tokens are aligned with the minimum-edit-distance alignment; token accuracy is matched tokens ÷ the longer sequence.
            </Notice>
          </div>
        </Card>
      </div>
    </>
  );
}
