import { RefreshCw, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { api, ApiError, type KbStatus } from "../api";
import { Markdown } from "../components/Markdown";
import { Badge, Button, Card, ErrorList, Notice, PageHeader, Spinner, Status } from "../components/ui";
import type { Passage, ProviderInfo } from "../types";

export default function Knowledge() {
  const [status, setStatus] = useState<KbStatus | null>(null);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState<"ask" | "search" | "build" | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [answer, setAnswer] = useState<{ question: string; answer: string; passages: Passage[]; provider: ProviderInfo; note: string | null } | null>(null);
  const [results, setResults] = useState<Passage[] | null>(null);

  const refresh = () => api.kbStatus().then(setStatus).catch((e: ApiError) => setErr(e));
  useEffect(() => {
    refresh();
    const t = setInterval(() => {
      api.kbStatus().then((s) => { setStatus(s); if (s.status === "ready" || s.status === "error") clearInterval(t); });
    }, 4000);
    return () => clearInterval(t);
  }, []);

  async function ask(question: string) {
    if (question.trim().length < 2) return;
    setQ(question);
    setBusy("ask");
    setErr(null);
    setResults(null);
    try { setAnswer(await api.kbAsk(question, 5)); } catch (e) { setErr(e as ApiError); } finally { setBusy(null); }
  }
  async function search() {
    if (q.trim().length < 2) return;
    setBusy("search");
    setErr(null);
    setAnswer(null);
    try { setResults((await api.kbSearch(q, 8)).results); } catch (e) { setErr(e as ApiError); } finally { setBusy(null); }
  }
  async function rebuild() {
    setBusy("build");
    try { setStatus(await api.kbBuild(true)); } catch (e) { setErr(e as ApiError); } finally { setBusy(null); }
  }

  const ready = status?.status === "ready";
  return (
    <>
      <PageHeader eyebrow="Insights" title="Research Knowledge Base"
        description="Retrieval-augmented answers grounded in the research paper. Research explanations here are kept separate from conclusions about your own experiment." />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="space-y-6">
          <Card>
            <form className="flex flex-col gap-2" onSubmit={(e) => { e.preventDefault(); ask(q); }}>
              <label htmlFor="kb-q" className="label">Question about the research</label>
              <input id="kb-q" value={q} onChange={(e) => setQ(e.target.value)} maxLength={1000} placeholder="e.g. Why can exact match make abilities look emergent?"
                className="field" />
              <div className="flex flex-wrap gap-2">
                <Button variant="primary" type="submit" loading={busy === "ask"} disabled={!ready}>Ask</Button>
                <Button type="button" onClick={search} loading={busy === "search"} disabled={!ready}><Search className="size-4" /> Passages only</Button>
              </div>
            </form>
            {status && (
              <div className="mt-4 flex flex-wrap gap-2">
                {status.topics.map((t) => (
                  <button key={t.id} disabled={!ready} onClick={() => ask(t.query)}
                    className="rounded-full border border-line bg-raised/60 px-3 py-1.5 text-xs text-ink2 transition hover:border-accent/50 hover:bg-accent/8 hover:text-ink disabled:opacity-50">{t.label}</button>
                ))}
              </div>
            )}
          </Card>
          <ErrorList error={err} />
          {busy === "ask" && <Spinner label="Retrieving passages and writing an answer…" />}
          {answer && (
            <Card title={answer.question} subtitle={`From the research literature · ${answer.provider.provider} · ${answer.provider.model}`}>
              {answer.note && <div className="mb-3"><Notice>{answer.note}</Notice></div>}
              <Markdown>{answer.answer}</Markdown>
              <PassageList passages={answer.passages} title="Retrieved passages" />
            </Card>
          )}
          {results && <Card title={`Passages for “${q}”`}><PassageList passages={results} /></Card>}
        </div>

        <Card title="Knowledge base" className="lg:sticky lg:top-24 lg:self-start">
          {!status ? <Spinner /> : (
            <div className="space-y-3 text-sm">
              <Status level={ready ? "good" : status.status === "error" ? "critical" : "info"}>
                {ready ? "Ready" : status.status === "building" ? "Building index…" : status.status === "error" ? "Error" : "Not built"}
              </Status>
              {status.error && <p className="text-xs text-bad">{status.error}</p>}
              <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                <dt className="text-ink2">Vector store</dt><dd>{status.vector_store}</dd>
                <dt className="text-ink2">Embeddings</dt><dd className="break-all">{status.embedder ?? "–"}</dd>
                <dt className="text-ink2">Chunks</dt><dd>{status.n_chunks ?? "–"}</dd>
                <dt className="text-ink2">Pages</dt><dd>{status.n_pages ?? "–"}</dd>
              </dl>
              <div className="border-t border-line pt-3">
                <div className="text-xs font-medium text-ink2">Sources</div>
                {status.papers.map((p) => (
                  <div key={p.file} className="mt-1.5">
                    <div className="font-medium leading-snug">{p.title}</div>
                    <div className="text-xs text-ink2">{p.authors}{p.year ? `, ${p.year}` : ""}</div>
                  </div>
                ))}
              </div>
              <p className="border-t border-line pt-3 text-xs leading-relaxed text-ink2">
                Pipeline: PDF text extraction → cleaning → page-aware ~900-character chunks with one-sentence overlap →
                embeddings → vector store (both listed above). The References section is excluded from retrieval.
              </p>
              <Button onClick={rebuild} loading={busy === "build"}><RefreshCw className="size-4" /> Rebuild index</Button>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}

function PassageList({ passages, title }: { passages: Passage[]; title?: string }) {
  return (
    <div className="mt-4">
      {title && <div className="mb-2 text-xs font-medium text-ink2">{title}</div>}
      <ul className="space-y-3">
        {passages.map((p, i) => (
          <li key={i} className="rounded-xl border border-line bg-raised/40 p-4 transition hover:border-line-strong">
            <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
              <Badge tone="accent">{p.citation}</Badge>
              {p.section && <span className="text-ink2">{p.section}</span>}
              <span className="ml-auto text-ink2">relevance {p.score.toFixed(2)}</span>
            </div>
            <p className="text-sm leading-relaxed">{p.text}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}
