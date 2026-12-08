import { AlertTriangle, CheckCircle2, Info, Loader2, XCircle } from "lucide-react";
import type { ButtonHTMLAttributes, CSSProperties, ReactNode } from "react";
import { Link } from "react-router-dom";

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

export function Card({ title, subtitle, actions, children, className, icon, bodyClassName }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
  /** Optional small icon shown in a tinted square before the title. */
  icon?: ReactNode;
  bodyClassName?: string;
}) {
  return (
    <section className={cx("card min-w-0", className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line/80 px-5 py-4 sm:px-6">
          <div className="flex min-w-0 flex-1 basis-72 items-start gap-3">
            {icon && <span className="mt-0.5 grid size-8 shrink-0 place-items-center rounded-lg bg-accent/10 text-accent ring-1 ring-accent/20">{icon}</span>}
            <div className="min-w-0">
              {title && <h2 className="text-[15px] font-semibold tracking-tight text-ink">{title}</h2>}
              {subtitle && <p className="mt-1 max-w-3xl text-xs leading-relaxed text-ink2">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cx("p-5 sm:p-6", bodyClassName)}>{children}</div>
    </section>
  );
}

export function PageHeader({ title, description, actions, eyebrow }: {
  title: string; description?: ReactNode; actions?: ReactNode; eyebrow?: ReactNode;
}) {
  return (
    <div className="mb-8 flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="min-w-0">
        {eyebrow && <div className="mb-2 text-xs font-semibold uppercase tracking-[0.14em] text-accent">{eyebrow}</div>}
        <h1 className="font-display text-[26px] font-semibold leading-tight tracking-tight text-ink sm:text-[30px]">{title}</h1>
        {description && <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink2">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

/** KPI tile. `tone` is a decorative accent colour for the icon chip and top edge (not a data encoding). */
export function StatTile({ label, value, hint, icon, tone }: {
  label: string; value: ReactNode; hint?: ReactNode; icon?: ReactNode; tone?: string;
}) {
  const t = tone ?? "var(--color-accent)";
  return (
    <div className="card group relative min-w-0 overflow-hidden px-4 py-4 transition sm:px-5 sm:py-5 duration-200 hover:-translate-y-0.5 hover:border-line-strong hover:shadow-lift">
      <span aria-hidden className="absolute inset-x-0 top-0 h-px opacity-70"
        style={{ background: `linear-gradient(90deg, transparent, ${t}, transparent)` }} />
      <span aria-hidden className="pointer-events-none absolute -right-10 -top-10 size-32 rounded-full opacity-[0.10] blur-2xl transition-opacity duration-300 group-hover:opacity-[0.18]"
        style={{ background: t }} />
      <div className="relative flex items-center justify-between gap-3">
        <span className="text-[11px] font-medium uppercase tracking-[0.08em] text-ink2 sm:text-xs">{label}</span>
        {icon && (
          <span className="grid size-9 shrink-0 place-items-center rounded-xl ring-1"
            style={{ color: t, background: `color-mix(in srgb, ${t} 14%, transparent)`, "--tw-ring-color": `color-mix(in srgb, ${t} 28%, transparent)` } as CSSProperties}>
            {icon}
          </span>
        )}
      </div>
      <div className="tabular relative mt-3 truncate font-display text-[24px] font-semibold sm:text-[28px] leading-none tracking-tight text-ink">{value}</div>
      {hint && <div className="relative mt-2 text-xs text-ink2">{hint}</div>}
    </div>
  );
}

type Variant = "primary" | "secondary" | "ghost" | "danger";
export function Button({ variant = "secondary", loading, children, className, ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; loading?: boolean }) {
  const styles: Record<Variant, string> = {
    primary: "border-transparent text-white bg-[linear-gradient(135deg,var(--color-accent),var(--color-accent2))] shadow-glow hover:brightness-110 active:brightness-95",
    secondary: "border-line bg-raised text-ink hover:border-line-strong hover:bg-surface",
    ghost: "border-transparent text-ink2 hover:bg-ink/6 hover:text-ink",
    danger: "border-line bg-raised text-bad hover:border-bad/40 hover:bg-bad/10",
  };
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-[10px] border px-3.5 py-2 text-sm font-medium transition duration-150",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 focus-visible:ring-offset-0",
        "disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none disabled:hover:brightness-100",
        styles[variant], className,
      )}
    >
      {loading && <Loader2 className="size-3.5 animate-spin" />}
      {children}
    </button>
  );
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "accent" }) {
  return (
    <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset",
      tone === "accent" ? "bg-accent/10 text-accent ring-accent/25" : "bg-ink/5 text-ink2 ring-line")}>{children}</span>
  );
}

const STATUS = {
  good: { Icon: CheckCircle2, color: "var(--color-good)" },
  warning: { Icon: AlertTriangle, color: "var(--color-warn)" },
  critical: { Icon: XCircle, color: "var(--color-bad)" },
  info: { Icon: Info, color: "var(--color-accent2)" },
} as const;
export type StatusLevel = keyof typeof STATUS;

/** Status is never colour alone: icon + label + colour. */
export function Status({ level, children }: { level: StatusLevel; children: ReactNode }) {
  const map = STATUS[level];
  return (
    <span className="inline-flex items-center gap-1.5 text-sm font-medium">
      <map.Icon className="size-4 shrink-0" style={{ color: map.color }} aria-hidden />
      {children}
    </span>
  );
}

/** Status as a tinted pill: icon + label, for headline states. */
export function StatusPill({ level, children }: { level: StatusLevel; children: ReactNode }) {
  const map = STATUS[level];
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ring-inset"
      style={{ color: map.color, background: `color-mix(in srgb, ${map.color} 12%, transparent)`, "--tw-ring-color": `color-mix(in srgb, ${map.color} 30%, transparent)` } as CSSProperties}>
      <map.Icon className="size-3.5 shrink-0" aria-hidden />
      {children}
    </span>
  );
}

export function sizeLevel(s: string | null | undefined): "good" | "warning" | "critical" {
  return s === "adequate" ? "good" : s === "insufficient" ? "critical" : "warning";
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warning" | "error"; title?: ReactNode; children?: ReactNode }) {
  const color = { info: "var(--color-accent2)", warning: "var(--color-warn)", error: "var(--color-bad)" }[tone];
  const Icon = { info: Info, warning: AlertTriangle, error: XCircle }[tone];
  return (
    <div className="relative flex gap-3 overflow-hidden rounded-xl border px-4 py-3 text-sm"
      style={{ borderColor: `color-mix(in srgb, ${color} 30%, transparent)`, background: `color-mix(in srgb, ${color} 7%, transparent)` }}>
      <span aria-hidden className="absolute inset-y-0 left-0 w-[3px]" style={{ background: color }} />
      <Icon className="mt-0.5 size-4 shrink-0" style={{ color }} aria-hidden />
      <div className="min-w-0">
        {title && <div className="font-medium text-ink">{title}</div>}
        {children && <div className={cx("leading-relaxed text-ink2", Boolean(title) && "mt-0.5")}>{children}</div>}
      </div>
    </div>
  );
}

export function ErrorList({ error }: { error: { message: string; errors?: string[] } | null }) {
  if (!error) return null;
  return (
    <Notice tone="error" title={error.message}>
      {error.errors && error.errors.length > 0 && (
        <ul className="mt-1 list-disc space-y-0.5 pl-4">{error.errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
      )}
    </Notice>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2.5 py-10 text-sm text-ink2">
      <Loader2 className="size-4 animate-spin text-accent" /> {label ?? "Loading…"}
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-line-strong bg-surface/40 px-6 py-14 text-center">
      <span className="mb-4 grid size-11 place-items-center rounded-xl bg-accent/10 text-accent ring-1 ring-accent/20"><Info className="size-5" /></span>
      <div className="text-[15px] font-semibold text-ink">{title}</div>
      {children && <div className="mt-1.5 max-w-md text-sm leading-relaxed text-ink2">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function NeedExperiment() {
  return (
    <Empty title="No evaluation selected" action={<Link to="/run"><Button variant="primary">Run an evaluation</Button></Link>}>
      Load the demo dataset or upload a CSV, then run an evaluation. Its results will appear here.
    </Empty>
  );
}

/** Segmented tabs. */
export function Tabs<T extends string>({ tabs, value, onChange }: { tabs: { id: T; label: string }[]; value: T; onChange: (t: T) => void }) {
  return (
    <div className="mb-6 overflow-x-auto">
      <div role="tablist" className="inline-flex min-w-max gap-1 rounded-xl border border-line bg-surface/70 p-1">
        {tabs.map((t) => (
          <button key={t.id} role="tab" aria-selected={value === t.id} onClick={() => onChange(t.id)}
            className={cx("rounded-lg px-3.5 py-1.5 text-sm font-medium transition duration-150",
              value === t.id
                ? "bg-raised text-ink shadow-card ring-1 ring-line-strong"
                : "text-ink2 hover:bg-ink/5 hover:text-ink")}>
            {t.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Select({ value, onChange, options, label, className }: {
  value: string; onChange: (v: string) => void; options: { value: string; label: string }[]; label?: string; className?: string;
}) {
  return (
    <label className={cx("inline-flex items-center gap-2 text-xs font-medium text-ink2", className)}>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)} className="field w-auto min-w-0 py-1.5">
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function Chip({ active, onClick, children, color }: { active: boolean; onClick: () => void; children: ReactNode; color?: string }) {
  return (
    <button onClick={onClick} aria-pressed={active}
      className={cx("inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition duration-150",
        active ? "border-line-strong bg-raised text-ink shadow-card" : "border-line text-ink2 hover:border-line-strong hover:text-ink")}>
      {color && <span className="size-2.5 rounded-full transition" style={{ background: active ? color : "transparent", border: `2px solid ${color}` }} />}
      {children}
    </button>
  );
}

export function Table({ head, rows, className }: { head: ReactNode[]; rows: ReactNode[][]; className?: string }) {
  return (
    <div className={cx("-mx-1 overflow-x-auto px-1", className)}>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-line text-left">
            {head.map((h, i) => (
              <th key={i} className="whitespace-nowrap px-3 pb-2.5 pt-1 text-[11px] font-semibold uppercase tracking-[0.06em] text-ink3 first:pl-2">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody className="tabular">
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line/60 transition-colors last:border-0 hover:bg-ink/[0.025]">
              {r.map((c, j) => <td key={j} className="px-3 py-2.5 align-top text-ink first:pl-2">{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
