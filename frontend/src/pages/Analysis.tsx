import { BookOpen, Send, ShieldCheck, Sparkles, Trash2, Wrench } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import { Markdown } from "../components/Markdown";
import { Badge, Button, Card, Empty, ErrorList, NeedExperiment, Notice, PageHeader, Spinner, Status } from "../components/ui";
import { when } from "../lib/format";
import { useSelectedExperiment } from "../state";
import type { AnalysisDoc, ChatMsg, Citation, Grounding, ProviderInfo, ToolTrace } from "../types";

const SUGGESTIONS = [
  "Why does the largest model look significantly better under exact match?",
  "Does token-level performance show gradual improvement?",
  "Is my dataset large enough?",
  "Which metric should I consider when evaluating this task?",
  "What additional experiments should I perform?",
];

export function ToolTraceView({ trace }: { trace: ToolTrace[] }) {
  if (!trace.length) return null;
  return (
    <details className="mt-3 rounded-xl border border-line bg-raised/40 px-3 py-2 text-xs">
      <summary className="flex cursor-pointer items-center gap-1.5 text-ink2"><Wrench className="size-3.5" /> {trace.length} tool call(s): {[...new Set(trace.map((t) => t.tool))].join(", ")}</summary>
      <ol className="mt-2 space-y-2">
        {trace.map((t, i) => (
          <li key={i} className="rounded-md bg-ink/4 p-2">
            <div className="font-medium">{t.tool} <span className="font-normal text-ink2">· {t.duration_ms} ms{t.error ? ` · error: ${t.error}` : ""}</span></div>
            <div className="mt-0.5 break-all font-mono text-[11px] text-ink2">input: {JSON.stringify(t.input)}</div>
            <div className="mt-0.5 line-clamp-3 break-all font-mono text-[11px] text-ink2">output: {t.output_preview}</div>
          </li>
        ))}
      </ol>
    </details>
  );
}

export function Citations({ items }: { items: Citation[] }) {
  if (!items.length) return null;
  return (
    <details className="mt-2 rounded-xl border border-line bg-raised/40 px-3 py-2 text-xs">
      <summary className="flex cursor-pointer items-center gap-1.5 text-ink2"><BookOpen className="size-3.5" /> Research passages used ({items.length})</summary>
      <ul className="mt-2 space-y-2">
        {items.map((c, i) => (
          <li key={i}><div className="font-medium">{c.citation}{c.section ? ` · ${c.section}` : ""}</div>
            <p className="mt-0.5 line-clamp-4 text-ink2">{c.text}</p></li>
        ))}
      </ul>
    </details>
  );
}

function GroundingBadge({ g }: { g: Grounding | null }) {
  if (!g || !g.checked) return null;
  return g.unverified.length === 0
    ? <span title="Every decimal or percentage in the answer was found in this turn's tool outputs."><Status level="good"><span className="text-xs font-normal">{g.checked} number(s) checked against tool outputs</span></Status></span>
    : <span title={`Not found in tool outputs: ${g.unverified.join(", ")}`}><Status level="warning"><span className="text-xs font-normal">{g.unverified.length} of {g.checked} number(s) not found in tool outputs: {g.unverified.slice(0, 5).join(", ")}</span></Status></span>;
}

export default function Analysis() {
  const { exp, loading } = useSelectedExperiment();
  const [info, setInfo] = useState<(ProviderInfo & { tools: { name: string; description: string }[] }) | null>(null);
  const [analyses, setAnalyses] = useState<AnalysisDoc[]>([]);
  const [shown, setShown] = useState<number>(0);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);

  useEffect(() => { api.agentInfo().then(setInfo).catch(() => undefined); }, []);
  useEffect(() => {
    if (!exp) return;
    api.analyses(exp.id).then((a) => { setAnalyses(a); setShown(0); });
  }, [exp]);

  if (loading) return <Spinner />;
  if (!exp?.summary) return (<><PageHeader title="AI Analysis" /><NeedExperiment /></>);

  async function generate() {
    setBusy(true);
    setErr(null);
    try {
      const a = await api.createAnalysis(exp!.id);
      setAnalyses((cur) => [a, ...cur]);
      setShown(0);
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setBusy(false);
    }
  }
  const a = analyses[shown];

  return (
    <>
      <PageHeader eyebrow="Insights" title="AI Analysis"
        description="A tool-using analyst reads the computed metrics and statistics through read-only backend tools and explains them. It does not calculate metrics itself and cannot change results."
        actions={<Button variant="primary" onClick={generate} loading={busy}><Sparkles className="size-4" /> {analyses.length ? "Regenerate analysis" : "Generate analysis"}</Button>}
      />
      {info && (
        <div className="card mb-6 flex flex-wrap items-center gap-2 px-4 py-3 text-xs text-ink2">
          <span className="grid size-7 place-items-center rounded-lg bg-good/12 text-good"><ShieldCheck className="size-4" /></span>Analyst: <Badge tone="accent">{info.provider} · {info.model}</Badge>
          {info.note && <span>{info.note}</span>}
          <span className="ml-auto">Tools: {info.tools.map((t) => t.name).join(", ")}</span>
        </div>
      )}
      <ErrorList error={err} />
      <div className="mt-4 grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <Card title="Experiment analysis" subtitle={a ? `${a.provider} · ${a.model} · ${when(a.created_at)}` : undefined}
          actions={analyses.length > 1 && (
            <select aria-label="Analysis version" className="field w-auto py-1 text-xs" value={shown} onChange={(e) => setShown(Number(e.target.value))}>
              {analyses.map((x, i) => <option key={x.id} value={i}>{when(x.created_at)} · {x.provider}</option>)}
            </select>)}>
          {busy && !a ? <Spinner label="The analyst is calling tools and writing…" /> : a ? (
            <>
              <GroundingBadge g={a.grounding} />
              <div className="mt-3"><Markdown>{a.content}</Markdown></div>
              <ToolTraceView trace={a.tool_trace} />
              <Citations items={a.citations} />
            </>
          ) : (
            <Empty title="No analysis yet" action={<Button variant="primary" onClick={generate} loading={busy}>Generate analysis</Button>}>
              The analyst will compare the models under each metric, judge whether improvement is gradual or abrupt,
              assess sample size, and suggest further experiments.
            </Empty>
          )}
        </Card>
        <ChatPanel experimentId={exp.id} />
      </div>
    </>
  );
}

function ChatPanel({ experimentId }: { experimentId: number }) {
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => { api.chat(experimentId).then(setMsgs); }, [experimentId]);
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }); }, [msgs, busy]);

  async function send(message: string) {
    const m = message.trim();
    if (!m || busy) return;
    setBusy(true);
    setErr(null);
    setText("");
    const optimistic: ChatMsg = { id: -Date.now(), role: "user", content: m, provider: null, tool_trace: [], citations: [], grounding: null, elapsed_ms: null, created_at: new Date().toISOString() };
    setMsgs((cur) => [...cur, optimistic]);
    try {
      const reply = await api.sendChat(experimentId, m);
      setMsgs((cur) => [...cur, reply]);
    } catch (e) {
      setErr(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title="Ask about this experiment" subtitle="Answers use tool results from your experiment and passages from the research paper."
      actions={msgs.length > 0 && <Button variant="ghost" onClick={() => api.clearChat(experimentId).then(() => setMsgs([]))}><Trash2 className="size-4" /> Clear</Button>}>
      <div className="flex h-[620px] flex-col">
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
          {msgs.length === 0 && (
            <div className="space-y-2">
              <p className="text-xs text-ink2">Try one of these:</p>
              {SUGGESTIONS.map((s) => (
                <button key={s} onClick={() => send(s)} className="group flex w-full items-center gap-2.5 rounded-xl border border-line bg-raised/50 px-3.5 py-2.5 text-left text-sm text-ink transition hover:-translate-y-px hover:border-accent/50 hover:bg-accent/5"><Sparkles className="size-3.5 shrink-0 text-accent opacity-70 group-hover:opacity-100" />{s}</button>
              ))}
            </div>
          )}
          {msgs.map((m) => m.role === "user" ? (
            <div key={m.id} className="ml-10 rounded-2xl rounded-br-md bg-[linear-gradient(135deg,color-mix(in_srgb,var(--color-accent)_22%,transparent),color-mix(in_srgb,var(--color-accent2)_14%,transparent))] px-4 py-2.5 text-sm text-ink ring-1 ring-accent/20">{m.content}</div>
          ) : (
            <div key={m.id} className="mr-4 rounded-2xl rounded-bl-md border border-line bg-raised/50 px-4 py-3">
              <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] text-ink2">
                <Badge>{m.provider}</Badge>{m.elapsed_ms !== null && <span>{(m.elapsed_ms / 1000).toFixed(1)} s</span>}
                <GroundingBadge g={m.grounding} />
              </div>
              <Markdown>{m.content}</Markdown>
              <ToolTraceView trace={m.tool_trace} />
              <Citations items={m.citations} />
            </div>
          ))}
          {busy && <Spinner label="Analyst is working…" />}
          <div ref={end} />
        </div>
        {err && <div className="mt-3"><ErrorList error={err} /></div>}
        <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); send(text); }}>
          <input value={text} onChange={(e) => setText(e.target.value)} maxLength={2000} placeholder="Ask a question about your results…"
            className="field min-w-0 flex-1" />
          <Button variant="primary" type="submit" disabled={!text.trim()} loading={busy} aria-label="Send"><Send className="size-4" /></Button>
        </form>
        <p className="mb-4 mt-2 text-[11px] text-ink3">Your dataset's text is passed to the analyst as data only. Numbers in answers are checked against tool outputs.</p>
      </div>
      <Notice title="How to read answers">“From your experiment” sections come from MetricLens tool results; “From the research literature” sections come from the paper and are cited by page.</Notice>
    </Card>
  );
}
