import { Download, FileUp, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, ApiError } from "../api";
import { Badge, Button, Card, ErrorList, Notice, PageHeader, Table, cx } from "../components/ui";
import { when } from "../lib/format";
import type { Dataset } from "../types";

const COLUMNS = [
  ["model_name", "required", "Name or identifier of the model."],
  ["task", "required", "Evaluation task the item belongs to."],
  ["input", "required", "The question or prompt given to the model."],
  ["expected_output", "required", "The reference (correct) answer."],
  ["generated_output", "required", "The model's answer. Empty answers are scored as wrong."],
  ["model_size", "optional", "Parameter count, e.g. 125M, 1.3B, 7e9. Enables scaling analysis; omit to compare versions."],
  ["probability / confidence", "optional", "Model's probability (0–1) that its answer is correct. Enables the Brier score; never estimated."],
];

export default function UploadPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [current, setCurrent] = useState<Dataset | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState<"upload" | "demo" | null>(null);
  const [drag, setDrag] = useState(false);
  const [limits, setLimits] = useState<{ max_upload_mb: number; max_rows: number } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const nav = useNavigate();

  const refresh = () => api.datasets().then(setDatasets).catch(() => undefined);
  useEffect(() => {
    refresh();
    api.health().then((h) => setLimits(h.limits)).catch(() => undefined);
  }, []);

  async function handle(fn: () => Promise<Dataset>, kind: "upload" | "demo") {
    setBusy(kind);
    setErr(null);
    try {
      setCurrent(await fn());
      refresh();
    } catch (e) {
      setErr(e as ApiError);
      setCurrent(null);
    } finally {
      setBusy(null);
    }
  }

  function onFile(f: File | undefined) {
    if (!f) return;
    handle(() => api.uploadDataset(f), "upload");
  }

  return (
    <>
      <PageHeader
        eyebrow="Data"
        title="Upload Dataset"
        description="Upload a CSV with one row per model answer. Files are validated before anything is stored; text in the file is treated as data only."
        actions={<>
          <a href="/api/datasets/sample-template"><Button><Download className="size-4" /> Sample CSV</Button></a>
          <Button variant="primary" loading={busy === "demo"} onClick={() => handle(api.loadDemo, "demo")}>Load demo dataset</Button>
        </>}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="space-y-6">
          <div
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]); }}
            className={cx("group flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-14 text-center transition duration-200",
              drag ? "border-accent bg-accent/8" : "border-line-strong bg-surface/60 hover:border-accent/50 hover:bg-surface")}
          >
            <span className="grid size-14 place-items-center rounded-2xl bg-[linear-gradient(135deg,color-mix(in_srgb,var(--color-accent)_22%,transparent),color-mix(in_srgb,var(--color-accent2)_14%,transparent))] text-accent ring-1 ring-accent/25 transition group-hover:scale-105">
              <FileUp className="size-6" />
            </span>
            <p className="mt-4 text-[15px] font-semibold text-ink">Drop a CSV file here</p>
            <p className="mt-1 text-xs text-ink2">
              {limits ? `Up to ${limits.max_upload_mb} MB and ${limits.max_rows.toLocaleString()} rows.` : "CSV only."}
            </p>
            <Button variant="primary" className="mt-5" loading={busy === "upload"} onClick={() => input.current?.click()}>Choose file</Button>
            <input ref={input} type="file" accept=".csv,text/csv" className="hidden"
              onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
          </div>

          <ErrorList error={err} />

          {current && (
            <Card
              title={<>{current.name} <Badge>{current.source === "demo" ? "demo (simulated)" : "upload"}</Badge></>}
              subtitle={`${current.n_rows.toLocaleString()} rows · ${current.n_models} models · ${current.n_tasks} tasks`}
              actions={<Button variant="primary" onClick={() => nav(`/run?dataset=${current.id}`)}>Run evaluation</Button>}
            >
              <div className="mb-4 flex flex-wrap gap-2">
                <Badge tone={current.has_model_size ? "accent" : "neutral"}>{current.has_model_size ? "model sizes: yes" : "model sizes: no"}</Badge>
                <Badge tone={current.has_probability ? "accent" : "neutral"}>{current.has_probability ? "probabilities: yes (Brier)" : "probabilities: no"}</Badge>
              </div>
              {current.warnings.length > 0 && (
                <div className="mb-4">
                  <Notice tone="warning" title="Validation notes">
                    <ul className="list-disc space-y-0.5 pl-4">{current.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
                  </Notice>
                </div>
              )}
              {current.preview && (
                <Table
                  head={Object.keys(current.preview[0] ?? {})}
                  rows={current.preview.map((r) => Object.values(r).map((v) => <span className="line-clamp-2 max-w-[16rem]">{String(v ?? "")}</span>))}
                />
              )}
            </Card>
          )}

          <Card title="Datasets" subtitle="Stored datasets. Deleting one also deletes its evaluations.">
            {datasets.length === 0 ? <p className="text-sm text-ink2">No datasets yet.</p> : (
              <Table
                head={["Name", "Source", "Rows", "Models", "Tasks", "Evaluations", "Uploaded", ""]}
                rows={datasets.map((d) => [
                  <button className="text-left font-medium text-ink transition hover:text-accent" onClick={() => api.dataset(d.id).then(setCurrent)}>{d.name}</button>,
                  d.source, d.n_rows.toLocaleString(), d.n_models, d.n_tasks, d.experiment_count,
                  <span className="text-ink2">{when(d.created_at)}</span>,
                  <div className="flex justify-end gap-1">
                    <Button variant="ghost" onClick={() => nav(`/run?dataset=${d.id}`)}>Evaluate</Button>
                    <Button variant="ghost" aria-label="Delete dataset"
                      onClick={() => confirm(`Delete "${d.name}" and its evaluations?`) && api.deleteDataset(d.id).then(() => { refresh(); if (current?.id === d.id) setCurrent(null); })}>
                      <Trash2 className="size-4" />
                    </Button>
                  </div>,
                ])}
              />
            )}
          </Card>
        </div>

        <Card title="CSV format" subtitle="Column names are case-insensitive; spaces become underscores." className="lg:sticky lg:top-24 lg:self-start">
          <ul className="space-y-3.5 text-sm">
            {COLUMNS.map(([c, req, d]) => (
              <li key={c}>
                <div className="flex items-center gap-2"><code className="rounded-md bg-accent/10 px-1.5 py-0.5 font-mono text-xs font-semibold text-accent">{c}</code><Badge tone={req === "required" ? "accent" : "neutral"}>{req}</Badge></div>
                <p className="mt-0.5 text-xs text-ink2">{d}</p>
              </li>
            ))}
          </ul>
          <div className="mt-5 border-t border-line pt-4 text-xs text-ink2">
            <a className="font-medium text-accent underline" href="/api/datasets/demo/download">Download the full demo dataset</a>
            {" "}(1,080 rows of simulated outputs from six model sizes on three tasks).
          </div>
        </Card>
      </div>
    </>
  );
}
