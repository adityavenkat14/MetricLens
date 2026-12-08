import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api } from "./api";
import type { Experiment, MetricDef, MetricKey } from "./types";

interface AppState {
  dark: boolean;
  toggleTheme: () => void;
  experiments: Experiment[];
  refreshExperiments: () => Promise<Experiment[]>;
  experimentId: number | null;
  setExperimentId: (id: number | null) => void;
  metricDefs: Record<MetricKey, MetricDef> | null;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [experimentId, setExperimentIdState] = useState<number | null>(() => {
    const v = localStorage.getItem("ml-experiment");
    return v ? Number(v) : null;
  });
  const [metricDefs, setMetricDefs] = useState<Record<MetricKey, MetricDef> | null>(null);

  const toggleTheme = useCallback(() => {
    setDark((d) => {
      const next = !d;
      document.documentElement.classList.toggle("dark", next);
      localStorage.setItem("ml-theme", next ? "dark" : "light");
      return next;
    });
  }, []);

  const setExperimentId = useCallback((id: number | null) => {
    setExperimentIdState(id);
    if (id) localStorage.setItem("ml-experiment", String(id));
    else localStorage.removeItem("ml-experiment");
  }, []);

  const refreshExperiments = useCallback(async () => {
    const list = await api.experiments();
    setExperiments(list);
    return list;
  }, []);

  useEffect(() => {
    api.metricDefs().then(setMetricDefs).catch(() => undefined);
    refreshExperiments()
      .then((list) => {
        const completed = list.filter((e) => e.status === "completed");
        setExperimentIdState((cur) => {
          if (cur && completed.some((e) => e.id === cur)) return cur;
          return completed[0]?.id ?? null;
        });
      })
      .catch(() => undefined);
  }, [refreshExperiments]);

  const value = useMemo(
    () => ({ dark, toggleTheme, experiments, refreshExperiments, experimentId, setExperimentId, metricDefs }),
    [dark, toggleTheme, experiments, refreshExperiments, experimentId, setExperimentId, metricDefs],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useApp outside provider");
  return c;
}

/** Loads the full selected experiment (summary + statistics). */
export function useSelectedExperiment() {
  const { experimentId } = useApp();
  const [exp, setExp] = useState<Experiment | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!experimentId) {
      setExp(null);
      return;
    }
    let live = true;
    setLoading(true);
    setError(null);
    api
      .experiment(experimentId)
      .then((e) => live && setExp(e))
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [experimentId]);
  return { exp, loading, error };
}
