import { useId, type ReactNode } from "react";
import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, ErrorBar, Line, ReferenceArea, ResponsiveContainer, Scatter,
  Tooltip, XAxis, YAxis,
} from "recharts";
import { fmt, modelSize } from "../lib/format";
import { usePalette } from "../lib/palette";

export interface Series {
  key: string;
  label: string;
  color: string;
  /** Dashed line with hollow markers, for a series that often sits on top of another one. */
  dashed?: boolean;
}

/** Legend: a swatch that matches the mark (line + marker, dashed + hollow), with the label in a text colour. */
export function Legend({ items, kind = "line" }: { items: Series[]; kind?: "line" | "bar" }) {
  return (
    <div className="mb-3 flex flex-wrap gap-x-2 gap-y-1.5 text-xs text-ink2">
      {items.map((s) => (
        <span key={s.key} className="inline-flex items-center gap-2 rounded-full border border-line bg-raised/60 py-1 pl-2 pr-2.5">
          {kind === "bar" ? (
            <span className="size-2.5 rounded-[3px]" style={{ background: s.color }} />
          ) : (
            <svg width="22" height="10" aria-hidden className="shrink-0">
              <line x1="1" y1="5" x2="21" y2="5" stroke={s.color} strokeWidth="2" strokeDasharray={s.dashed ? "4 3" : undefined} />
              <circle cx="11" cy="5" r="3.2" fill={s.dashed ? "var(--color-surface)" : s.color} stroke={s.color} strokeWidth="1.6" />
            </svg>
          )}
          {s.label}
        </span>
      ))}
    </div>
  );
}

function TooltipBox({ title, rows }: { title: ReactNode; rows: { color?: string; label: string; value: string; dashed?: boolean }[] }) {
  return (
    <div className="min-w-48 rounded-xl border border-line-strong bg-surface/95 px-3.5 py-2.5 text-xs shadow-lift backdrop-blur-md">
      <div className="mb-1.5 border-b border-line pb-1.5 font-semibold text-ink">{title}</div>
      {rows.map((r, i) => (
        <div key={i} className="flex items-center justify-between gap-5 py-[3px]">
          <span className="inline-flex items-center gap-2 text-ink2">
            {r.color && <span className="size-2 rounded-full" style={r.dashed ? { border: `1.5px solid ${r.color}` } : { background: r.color }} />}
            {r.label}
          </span>
          <span className="tabular font-semibold text-ink">{r.value}</span>
        </div>
      ))}
    </div>
  );
}

function useAxis() {
  const p = usePalette();
  return {
    tick: { fill: p.ink2, fontSize: 11 },
    axisLine: { stroke: p.axis },
    tickLine: false as const,
    grid: <CartesianGrid stroke={p.grid} strokeDasharray="3 5" vertical={false} />,
    axisLabel: (value: string, axis: "x" | "y") => axis === "x"
      ? { value, position: "insideBottom" as const, offset: -4, fill: p.ink2, fontSize: 11 }
      : { value, angle: -90, position: "insideLeft" as const, fill: p.ink2, fontSize: 11, style: { textAnchor: "middle" as const }, dx: 4 },
    p,
  };
}

/** Chart body framing: a faint inset panel so the plot reads as one object on the card. */
function Frame({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-line/70 bg-plane/40 px-2 pb-1 pt-3 dark:bg-plane/30">{children}</div>;
}

/**
 * Line chart across models. Uses a log-scaled numeric x axis when every model has a size,
 * otherwise categorical model order (no invented scale). A single series gets a soft area fill.
 */
export function ModelLineChart({ rows, series, hasSize, yDomain, height = 300, highlight, yLabel, xLabel }: {
  rows: Record<string, number | string | null>[]; // must contain model, size
  series: Series[];
  hasSize: boolean;
  yDomain?: [number | "auto", number | "auto"];
  height?: number;
  highlight?: [string, string] | null; // models bounding a highlighted step
  yLabel?: string;
  xLabel?: string;
}) {
  const { tick, axisLine, tickLine, grid, axisLabel, p } = useAxis();
  const gid = useId().replace(/:/g, "");
  const xKey = hasSize ? "size" : "model";
  const sizes = rows.map((r) => r.size as number);
  const byX = new Map(rows.map((r) => [hasSize ? r.size : r.model, r.model as string]));
  const hl = highlight ? rows.filter((r) => highlight.includes(r.model as string)).map((r) => r[xKey]) : null;
  const single = series.length === 1;
  const xl = xLabel ?? (hasSize ? "Model size (parameters, log scale)" : "Model");
  return (
    <div>
      <Legend items={series} />
      <Frame>
        <ResponsiveContainer width="100%" height={height}>
          <ComposedChart data={rows} margin={{ top: 8, right: 18, bottom: 18, left: yLabel ? 10 : 0 }}>
            <defs>
              {single && (
                <linearGradient id={`fill-${gid}`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={series[0].color} stopOpacity={0.28} />
                  <stop offset="100%" stopColor={series[0].color} stopOpacity={0} />
                </linearGradient>
              )}
            </defs>
            {grid}
            {hl && hl.length === 2 && (
              <ReferenceArea x1={hl[0] as never} x2={hl[1] as never} fill={p.highlight} fillOpacity={0.12}
                stroke={p.highlight} strokeOpacity={0.35} strokeDasharray="3 3" />
            )}
            <XAxis
              dataKey={xKey}
              type={hasSize ? "number" : "category"}
              scale={hasSize ? "log" : "auto"}
              domain={hasSize ? ["dataMin", "dataMax"] : undefined}
              ticks={hasSize ? sizes : undefined}
              tickFormatter={(v) => (hasSize ? `${byX.get(v) ?? modelSize(v)}` : String(v))}
              tick={tick} axisLine={axisLine} tickLine={tickLine} padding={{ left: 16, right: 16 }}
              allowDuplicatedCategory={false} tickMargin={8}
              label={axisLabel(xl, "x")}
            />
            <YAxis domain={yDomain ?? [0, 1]} tick={tick} axisLine={false} tickLine={tickLine} width={yLabel ? 52 : 44}
              ticks={yDomain && (yDomain[1] === "auto" || yDomain[1] > 1.2) ? undefined : [0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={(v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(2))}
              label={yLabel ? axisLabel(yLabel, "y") : undefined} />
            <Tooltip
              cursor={{ stroke: p.axis, strokeDasharray: "3 3" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as Record<string, number | string>;
                return (
                  <TooltipBox
                    title={<>{row.model}{hasSize && <span className="ml-1 font-normal text-ink2">({modelSize(row.size as number)})</span>}</>}
                    rows={series.map((s) => ({ color: s.color, dashed: s.dashed, label: s.label, value: fmt(row[s.key] as number) }))}
                  />
                );
              }}
            />
            {single && (
              <Area dataKey={series[0].key} stroke="none" fill={`url(#fill-${gid})`} isAnimationActive={false}
                tooltipType="none" activeDot={false} connectNulls />
            )}
            {series.map((s) => (
              <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} isAnimationActive={false}
                strokeDasharray={s.dashed ? "6 4" : undefined}
                dot={s.dashed ? { r: 4, fill: p.surface, stroke: s.color, strokeWidth: 2 } : { r: 4, fill: s.color, stroke: p.surface, strokeWidth: 2 }}
                activeDot={{ r: 6, fill: s.color, stroke: p.surface, strokeWidth: 2 }}
                connectNulls />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    </div>
  );
}

/** Grouped bars: one group per category (model), one bar per series. */
export function GroupedBarChart({ rows, series, categoryKey, yDomain, height = 300, valueFmt = (v: number) => fmt(v), yLabel, xLabel }: {
  rows: Record<string, number | string | null>[];
  series: Series[];
  categoryKey: string;
  yDomain?: [number | "auto", number | "auto"];
  height?: number;
  valueFmt?: (v: number) => string;
  yLabel?: string;
  xLabel?: string;
}) {
  const { tick, axisLine, tickLine, grid, axisLabel, p } = useAxis();
  const dense = rows.length > 12;
  return (
    <div>
      <Legend items={series} kind="bar" />
      <Frame>
        <ResponsiveContainer width="100%" height={height}>
          <BarChart data={rows} margin={{ top: 8, right: 10, bottom: xLabel ? 18 : 4, left: yLabel ? 10 : 0 }} barGap={2} barCategoryGap="24%">
            {grid}
            <XAxis dataKey={categoryKey} tick={dense ? { ...tick, textAnchor: "end" } : tick} angle={dense ? -35 : 0} height={dense ? 64 : 30}
              axisLine={axisLine} tickLine={tickLine} interval={0} tickMargin={dense ? 4 : 8}
              label={xLabel ? axisLabel(xLabel, "x") : undefined} />
            <YAxis domain={yDomain ?? [0, "auto"]} tick={tick} axisLine={false} tickLine={tickLine} width={yLabel ? 52 : 44}
              label={yLabel ? axisLabel(yLabel, "y") : undefined} />
            <Tooltip
              cursor={{ fill: p.ink, fillOpacity: 0.04, radius: 6 } as never}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as Record<string, number | string>;
                return <TooltipBox title={row[categoryKey]} rows={series.map((s) => ({ color: s.color, label: s.label, value: valueFmt(row[s.key] as number) }))} />;
              }}
            />
            {series.map((s) => (
              // barGap={2} keeps a 2px gap between adjacent bars in a group.
              <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color}
                radius={[4, 4, 0, 0]} maxBarSize={34} isAnimationActive={false} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </Frame>
    </div>
  );
}

function errOf(r: { mean: number | null; lo: number | null; hi: number | null }): [number, number] | undefined {
  if (r.mean === null) return undefined;
  const e: [number, number] = [r.mean - (r.lo ?? r.mean), (r.hi ?? r.mean) - r.mean];
  return e[0] === 0 && e[1] === 0 ? undefined : e; // a zero-width interval has no whisker to draw
}

/** Point estimates with confidence-interval whiskers. */
export function CIChart({ rows, color, height = 260, yDomain, label }: {
  rows: { model: string; mean: number | null; lo: number | null; hi: number | null; n?: number }[];
  color: string;
  height?: number;
  yDomain?: [number | "auto", number | "auto"];
  label: string;
}) {
  const { tick, axisLine, tickLine, grid, axisLabel, p } = useAxis();
  const dense = rows.length > 6;
  const data = rows.map((r) => ({ ...r, err: errOf(r) }));
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-ink2">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 rounded-full" style={{ background: color }} /> {label} (mean)</span>
        <span className="inline-flex items-center gap-2">
          <svg width="10" height="14" aria-hidden><path d="M2 1h6M5 1v12M2 13h6" stroke={p.ink2} strokeWidth="1.5" fill="none" /></svg>
          confidence interval
        </span>
      </div>
      <Frame>
        <ResponsiveContainer width="100%" height={height}>
          <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 10 }}>
            {grid}
            <XAxis dataKey="model" type="category" tick={dense ? { ...tick, textAnchor: "end" } : tick} angle={dense ? -35 : 0} height={dense ? 64 : 30}
              axisLine={axisLine} tickLine={tickLine} interval={0} padding={{ left: 20, right: 20 }} tickMargin={dense ? 4 : 8} />
            <YAxis domain={yDomain ?? [0, 1]} tick={tick} axisLine={false} tickLine={tickLine} width={52} label={axisLabel(label, "y")} />
            <Tooltip
              cursor={{ stroke: p.axis, strokeDasharray: "3 3" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const r = payload[0].payload as (typeof data)[number];
                return <TooltipBox title={r.model} rows={[
                  { color, label, value: fmt(r.mean) },
                  { label: "CI low", value: fmt(r.lo) },
                  { label: "CI high", value: fmt(r.hi) },
                  ...(r.n ? [{ label: "n", value: String(r.n) }] : []),
                ]} />;
              }}
            />
            <Scatter dataKey="mean" fill={color} isAnimationActive={false} shape={(props: { cx?: number; cy?: number }) =>
              <circle cx={props.cx} cy={props.cy} r={5.5} fill={color} stroke={p.surface} strokeWidth={2} />}>
              <ErrorBar dataKey="err" width={8} strokeWidth={1.5} stroke={p.ink2} direction="y" />
            </Scatter>
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    </div>
  );
}

/** Mean line with a 5–95% band per model, across subset fractions. */
export function BandChart({ fractions, models, colors, height = 300, yLabel }: {
  fractions: number[];
  models: { model: string; mean: number[]; p05: number[]; p95: number[] }[];
  colors: string[];
  height?: number;
  yLabel?: string;
}) {
  const { tick, axisLine, tickLine, grid, axisLabel, p } = useAxis();
  const data = fractions.map((f, i) => {
    const row: Record<string, number | [number, number]> = { fraction: f };
    models.forEach((m) => {
      row[`${m.model}__mean`] = m.mean[i];
      row[`${m.model}__band`] = [m.p05[i], m.p95[i]];
    });
    return row;
  });
  const series = models.map((m, i) => ({ key: m.model, label: m.model, color: colors[i % colors.length] }));
  return (
    <div>
      <Legend items={series} />
      <Frame>
        <ResponsiveContainer width="100%" height={height}>
          <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 18, left: yLabel ? 10 : 0 }}>
            {grid}
            <XAxis dataKey="fraction" type="number" domain={[0, 1]} ticks={fractions} tickFormatter={(v) => `${Math.round(v * 100)}%`}
              tick={tick} axisLine={axisLine} tickLine={tickLine} tickMargin={8} label={axisLabel("Share of test items used", "x")} />
            <YAxis domain={[0, 1]} tick={tick} axisLine={false} tickLine={tickLine} width={yLabel ? 52 : 44}
              label={yLabel ? axisLabel(yLabel, "y") : undefined} />
            <Tooltip
              cursor={{ stroke: p.axis, strokeDasharray: "3 3" }}
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as Record<string, number | [number, number]>;
                return <TooltipBox title={`${Math.round(Number(label) * 100)}% of items`} rows={series.map((s) => {
                  const band = row[`${s.key}__band`] as [number, number];
                  return { color: s.color, label: s.label, value: `${fmt(row[`${s.key}__mean`] as number)} (${fmt(band[0], 2)}–${fmt(band[1], 2)})` };
                })} />;
              }}
            />
            {series.map((s) => (
              <Area key={`${s.key}b`} dataKey={`${s.key}__band`} stroke="none" fill={s.color} fillOpacity={0.12} isAnimationActive={false} />
            ))}
            {series.map((s) => (
              <Line key={s.key} dataKey={`${s.key}__mean`} stroke={s.color} strokeWidth={2} isAnimationActive={false}
                dot={{ r: 4, fill: s.color, stroke: p.surface, strokeWidth: 2 }} activeDot={{ r: 6, fill: s.color, stroke: p.surface, strokeWidth: 2 }} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    </div>
  );
}
