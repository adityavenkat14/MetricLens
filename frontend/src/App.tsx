import {
  BarChart3, BookOpen, Bot, FileText, FlaskConical, Layers, LayoutDashboard, Menu, Moon, PlayCircle, Sun, Upload, X,
} from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { cx } from "./components/ui";
import Analysis from "./pages/Analysis";
import Compare from "./pages/Compare";
import Dashboard from "./pages/Dashboard";
import Knowledge from "./pages/Knowledge";
import Reports from "./pages/Reports";
import RunEvaluation from "./pages/RunEvaluation";
import UploadPage from "./pages/Upload";
import { useApp } from "./state";
import type { ProviderInfo } from "./types";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, group: "Overview" },
  { to: "/upload", label: "Upload Dataset", icon: Upload, group: "Evaluate" },
  { to: "/run", label: "Run Evaluation", icon: PlayCircle, group: "Evaluate" },
  { to: "/compare", label: "Compare Models", icon: BarChart3, group: "Evaluate" },
  { to: "/analysis", label: "AI Analysis", icon: Bot, group: "Insights" },
  { to: "/knowledge", label: "Research Knowledge Base", icon: BookOpen, group: "Insights" },
  { to: "/reports", label: "Reports", icon: FileText, group: "Insights" },
];
const GROUPS = ["Overview", "Evaluate", "Insights"];

function ExperimentPicker() {
  const { experiments, experimentId, setExperimentId } = useApp();
  const completed = experiments.filter((e) => e.status === "completed");
  if (!completed.length) {
    return <span className="rounded-full border border-dashed border-line-strong px-3 py-1.5 text-xs text-ink2">No evaluations yet</span>;
  }
  return (
    <label className="group flex min-w-0 items-center gap-2.5 rounded-xl border border-line bg-surface/80 py-1 pl-1 pr-1 shadow-card transition hover:border-line-strong">
      <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-[linear-gradient(135deg,var(--color-accent),var(--color-accent2))] text-white">
        <Layers className="size-4" />
      </span>
      <span className="hidden shrink-0 flex-col leading-tight sm:flex">
        <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-ink3">Active experiment</span>
      </span>
      <select
        value={experimentId ?? ""}
        onChange={(e) => setExperimentId(Number(e.target.value))}
        aria-label="Active experiment"
        className="field w-auto min-w-0 max-w-[13rem] truncate border-transparent bg-transparent py-1.5 font-medium hover:border-line sm:max-w-[22rem]"
      >
        {completed.map((e) => (
          <option key={e.id} value={e.id}>#{e.id} · {e.name}</option>
        ))}
      </select>
    </label>
  );
}

export default function App() {
  const { dark, toggleTheme } = useApp();
  const [open, setOpen] = useState(false);
  const [llm, setLlm] = useState<ProviderInfo | null>(null);
  const loc = useLocation();
  useEffect(() => setOpen(false), [loc.pathname]);
  useEffect(() => {
    api.health().then((h) => setLlm(h.llm)).catch(() => setLlm(null));
  }, []);
  const current = NAV.find((n) => (n.to === "/" ? loc.pathname === "/" : loc.pathname.startsWith(n.to)));

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[264px_1fr]">
      <aside className={cx(
        "fixed inset-y-0 left-0 z-40 flex w-[264px] flex-col border-r border-line shadow-[1px_0_0_rgb(255_255_255/0.02),8px_0_32px_-24px_rgb(0_0_0/0.6)] transition-transform duration-300 lg:sticky lg:top-0 lg:h-screen lg:translate-x-0",
        open ? "translate-x-0" : "-translate-x-full",
      )} style={{ background: "var(--sidebar-bg)" }}>
        <div className="flex h-16 items-center gap-3 px-5">
          <span className="grid size-9 place-items-center rounded-xl bg-[linear-gradient(135deg,var(--color-accent),var(--color-accent2))] text-white shadow-glow">
            <FlaskConical className="size-[18px]" />
          </span>
          <div className="leading-tight">
            <div className="font-display text-[15px] font-semibold tracking-tight text-ink">MetricLens</div>
            <div className="text-[11px] text-ink3">Model evaluation analytics</div>
          </div>
          <button className="ml-auto rounded-lg p-1.5 text-ink2 hover:bg-ink/5 hover:text-ink lg:hidden" onClick={() => setOpen(false)} aria-label="Close menu"><X className="size-4" /></button>
        </div>
        <div className="mx-5 h-px bg-[linear-gradient(90deg,transparent,var(--color-line-strong),transparent)]" />

        <nav className="flex-1 overflow-y-auto px-3 py-4">
          {GROUPS.map((g) => (
            <div key={g} className="mb-4">
              <div className="px-3 pb-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-ink3">{g}</div>
              <div className="space-y-0.5">
                {NAV.filter((n) => n.group === g).map(({ to, label, icon: Icon }) => (
                  <NavLink key={to} to={to} end={to === "/"}
                    className={({ isActive }) => cx(
                      "group relative flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition duration-150",
                      isActive
                        ? "bg-[linear-gradient(90deg,color-mix(in_srgb,var(--color-accent)_16%,transparent),color-mix(in_srgb,var(--color-accent2)_6%,transparent))] font-medium text-ink ring-1 ring-accent/20"
                        : "text-ink2 hover:bg-ink/[0.045] hover:text-ink",
                    )}>
                    {({ isActive }) => (
                      <>
                        {isActive && <span aria-hidden className="absolute -left-3 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-r-full bg-[linear-gradient(180deg,var(--color-accent),var(--color-accent2))]" />}
                        <span className={cx("grid size-7 shrink-0 place-items-center rounded-lg transition duration-150",
                          isActive ? "bg-accent/15 text-accent" : "text-ink3 group-hover:translate-x-0.5 group-hover:text-ink")}>
                          <Icon className="size-[17px]" />
                        </span>
                        <span className="truncate transition-transform duration-150 group-hover:translate-x-0.5">{label}</span>
                      </>
                    )}
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="p-3">
          <div className="rounded-xl border border-line bg-surface/60 p-3.5 text-xs">
            <div className="flex items-center gap-2">
              <span className={cx("size-2 rounded-full", llm ? (llm.provider === "offline" ? "bg-warn" : "bg-good") : "bg-bad")} aria-hidden />
              <span className="font-medium text-ink">Analyst model</span>
            </div>
            <div className="mt-1 truncate text-ink2">{llm ? `${llm.provider} · ${llm.model}` : "unavailable"}</div>
            {llm?.provider === "offline" && <div className="mt-1.5 leading-snug text-ink3">Set an API key in backend/.env to enable the LLM.</div>}
          </div>
        </div>
      </aside>
      {open && <div className="fixed inset-0 z-30 bg-black/50 backdrop-blur-sm lg:hidden" onClick={() => setOpen(false)} />}

      <div className="min-w-0">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-line/70 bg-plane/75 px-4 backdrop-blur-xl sm:px-8">
          <button className="rounded-lg p-1.5 text-ink2 hover:bg-ink/5 hover:text-ink lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu className="size-5" /></button>
          {current && (
            <div className="hidden items-center gap-2 text-sm text-ink2 md:flex">
              <span className="text-ink3">MetricLens</span><span className="text-ink3">/</span><span className="font-medium text-ink">{current.label}</span>
            </div>
          )}
          <div className="ml-auto flex min-w-0 items-center gap-2">
            <ExperimentPicker />
            <button onClick={toggleTheme}
              className="grid size-10 shrink-0 place-items-center rounded-xl border border-line bg-surface/80 text-ink2 shadow-card transition hover:border-line-strong hover:text-ink"
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} title={dark ? "Switch to light mode" : "Switch to dark mode"}>
              {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
          </div>
        </header>
        <main className="mx-auto max-w-[1360px] px-4 py-8 sm:px-8 lg:py-10">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/upload" element={<UploadPage />} />
            <Route path="/run" element={<RunEvaluation />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/analysis" element={<Analysis />} />
            <Route path="/knowledge" element={<Knowledge />} />
            <Route path="/reports" element={<Reports />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}
