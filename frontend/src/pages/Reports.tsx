import { Download, FileText, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api, ApiError } from "../api";
import { Badge, Button, Card, ErrorList, NeedExperiment, PageHeader, Spinner, Table } from "../components/ui";
import { bytes, when } from "../lib/format";
import { useSelectedExperiment } from "../state";
import type { ReportDoc } from "../types";

const CONTENTS = [
  "Experiment overview and configuration",
  "Dataset information and validation notes",
  "Models compared",
  "Metric definitions",
  "Performance tables with confidence intervals (overall and by task)",
  "Static charts: metric comparison, per-task trends, edit distance, CIs, sample-size sensitivity",
  "Statistical findings: emergence warnings, trend shapes, sample size, consecutive-model differences",
  "AI-generated interpretation (clearly labelled)",
  "Limitations and recommendations",
];

export default function Reports() {
  const { exp, loading } = useSelectedExperiment();
  const [reports, setReports] = useState<ReportDoc[]>([]);
  const [includeAi, setIncludeAi] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const refresh = () => api.reports().then(setReports);
  useEffect(() => { refresh(); }, []);

  async function generate() {
    if (!exp) return;
    setBusy(true);
    setErr(null);
    try {
      const r = await api.createReport(exp.id, includeAi);
      await refresh();
      window.open(r.download_url, "_blank", "noopener");
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  if (loading) return <Spinner />;
  return (
    <>
      <PageHeader eyebrow="Insights" title="Reports" description="Generate a PDF evaluation report from the stored results of an experiment." />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="space-y-6">
          {!exp?.summary ? <NeedExperiment /> : (
            <Card title={`Experiment #${exp.id} · ${exp.name}`} subtitle={`${exp.summary.n_models} models · ${exp.summary.n_samples.toLocaleString()} samples`}>
              <label className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-line bg-raised/50 px-3.5 py-3 text-sm transition hover:border-line-strong">
                <input type="checkbox" checked={includeAi} onChange={(e) => setIncludeAi(e.target.checked)} />
                Include the AI interpretation (uses the latest analysis, or generates one if none exists)
              </label>
              <div className="mt-4 flex gap-2">
                <Button variant="primary" onClick={generate} loading={busy}><FileText className="size-4" /> Generate PDF report</Button>
                <a href={`/api/experiments/${exp.id}/export.csv`}><Button><Download className="size-4" /> Per-sample CSV</Button></a>
              </div>
              <div className="mt-4"><ErrorList error={err} /></div>
            </Card>
          )}
        </div>
        <Card title="What the report contains">
          <ol className="space-y-2 text-sm">{CONTENTS.map((c, i) => <li key={c} className="flex gap-3"><span className="tabular grid size-6 shrink-0 place-items-center rounded-md bg-accent/10 text-[11px] font-semibold text-accent">{i + 1}</span><span className="pt-0.5 text-ink2">{c}</span></li>)}</ol>
        </Card>
      </div>
      <div className="mt-6">
          <Card title="Generated reports">
            {reports.length === 0 ? <p className="text-sm text-ink2">No reports yet.</p> : (
              <Table
                head={["Report", "Experiment", "AI interpretation", "Size", "Created", ""]}
                rows={reports.map((r) => [
                  <a className="font-medium hover:text-accent" href={r.download_url} target="_blank" rel="noreferrer">{r.filename}</a>,
                  `#${r.experiment_id} ${r.experiment_name ?? ""}`,
                  <Badge tone={r.includes_ai_interpretation ? "accent" : "neutral"}>{r.includes_ai_interpretation ? "included" : "not included"}</Badge>,
                  bytes(r.size_bytes),
                  <span className="text-ink2">{when(r.created_at)}</span>,
                  <div className="flex justify-end gap-1">
                    <a href={r.download_url}><Button variant="ghost" aria-label="Download"><Download className="size-4" /></Button></a>
                    <Button variant="ghost" aria-label="Delete report" onClick={() => confirm(`Delete ${r.filename}?`) && api.deleteReport(r.id).then(refresh)}><Trash2 className="size-4" /></Button>
                  </div>,
                ])}
              />
            )}
          </Card>
      </div>
    </>
  );
}
