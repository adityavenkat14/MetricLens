"""PDF report generation (ReportLab + static matplotlib charts), built only from stored, computed results."""
from __future__ import annotations

import html
import io
import re
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ..config import get_settings  # noqa: E402
from ..models import Analysis, Experiment, Report  # noqa: E402
from .metrics import METRICS  # noqa: E402

# Validated categorical palette (light mode), fixed slot order; ink and chrome colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METRIC_COLOR = {"exact_match": SERIES[0], "token_accuracy": SERIES[1], "edit_similarity": SERIES[2],
                "sample_correct": SERIES[3], "edit_distance": SERIES[4], "brier": SERIES[5]}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ------------------------------------------------------------------ charts
def _style_axes(ax, title: str, ylabel: str):
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _x(summary: dict):
    names = [m["model"] for m in summary["models"]]
    if summary["has_model_size"]:
        return [m["model_size"] for m in summary["models"]], names, True
    return list(range(len(names))), names, False


def chart_metric_comparison(summary: dict) -> io.BytesIO:
    xs, names, log = _x(summary)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    # Token accuracy and edit similarity often nearly coincide, so the second is dashed with hollow
    # markers to keep the line underneath visible.
    styles = {"exact_match": ("-", "o", 2.0), "token_accuracy": ("-", "o", 3.0), "edit_similarity": ("--", "s", 1.6)}
    for m in ("exact_match", "token_accuracy", "edit_similarity"):
        ys = [r["metrics"].get(m) for r in summary["models"]]
        ls, mk, lw = styles[m]
        ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, color=METRIC_COLOR[m],
                markerfacecolor="white" if m == "edit_similarity" else METRIC_COLOR[m], label=METRICS[m]["label"])
    if log:
        ax.set_xscale("log")
        ax.set_xticks(xs, names, fontsize=7)
        ax.minorticks_off()
        ax.set_xlabel("Model size (log scale)", fontsize=8, color=INK2)
    else:
        ax.set_xticks(xs, names, fontsize=7)
        ax.set_xlabel("Model (file order; no numeric scale)", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.02)
    _style_axes(ax, "Exact match vs partial-credit metrics across models", "Score (0–1)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    return _png(fig)


def chart_tasks(summary: dict, metric: str) -> io.BytesIO:
    xs, names, log = _x(summary)
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for i, task in enumerate(summary["tasks"][:8]):
        vals = {r["model"]: r["metrics"].get(metric) for r in summary["by_task"] if r["task"] == task}
        ax.plot(xs, [vals.get(n) for n in names], marker="o", markersize=4, linewidth=2, color=SERIES[i], label=task)
    if log:
        ax.set_xscale("log")
        ax.minorticks_off()
    ax.set_xticks(xs, names, fontsize=7)
    if METRICS[metric]["direction"] == "higher" and metric != "edit_distance":
        ax.set_ylim(0, 1.02)
    _style_axes(ax, f"{METRICS[metric]['label']} by task", METRICS[metric]["short"])
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    return _png(fig)


def chart_edit_distance(summary: dict) -> io.BytesIO:
    names = [m["model"] for m in summary["models"]]
    vals = [m["metrics"]["edit_distance"] for m in summary["models"]]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    ax.bar(names, vals, color=METRIC_COLOR["edit_distance"], width=0.55)
    _style_axes(ax, "Average token edit distance (lower is better)", "Edits per answer")
    ax.tick_params(axis="x", labelsize=7)
    return _png(fig)


def chart_ci(summary: dict, stats: dict, metric: str = "exact_match") -> io.BytesIO:
    names = [m["model"] for m in summary["models"]]
    ci = stats["confidence_intervals"]["models"]
    means = [ci[n][metric]["mean"] for n in names]
    lo = [ci[n][metric]["mean"] - ci[n][metric]["lo"] for n in names]
    hi = [ci[n][metric]["hi"] - ci[n][metric]["mean"] for n in names]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    ax.errorbar(names, means, yerr=[lo, hi], fmt="o", color=METRIC_COLOR[metric], ecolor=INK2, elinewidth=1.2, capsize=3, markersize=5)
    _style_axes(ax, f"{METRICS[metric]['label']} with {int(stats['confidence_intervals']['ci_level'] * 100)}% bootstrap CI", "Score")
    ax.tick_params(axis="x", labelsize=7)
    return _png(fig)


def chart_subsets(stats: dict, metric: str = "exact_match") -> io.BytesIO | None:
    data = stats.get("subset_stability", {}).get("metrics", {}).get(metric)
    if not data:
        return None
    fr = [f["fraction"] for f in data["by_fraction"]]
    models = list(data["by_fraction"][0]["models"].keys())
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for i, m in enumerate(models[:8]):
        mean = [f["models"][m]["mean"] for f in data["by_fraction"]]
        p05 = [f["models"][m]["p05"] for f in data["by_fraction"]]
        p95 = [f["models"][m]["p95"] for f in data["by_fraction"]]
        ax.fill_between(fr, p05, p95, color=SERIES[i], alpha=0.12, linewidth=0)
        ax.plot(fr, mean, color=SERIES[i], linewidth=2, label=m)
    ax.set_xticks(fr, [f"{int(f * 100)}%" for f in fr])
    _style_axes(ax, f"Sample-size sensitivity: {METRICS[metric]['label']} on random subsets (5–95% band)", "Score")
    ax.set_xlabel("Share of test items used", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="lower right")
    return _png(fig)


# ------------------------------------------------------------------ text helpers
_FONTS_READY = False


def _register_fonts() -> tuple[str, str, str]:
    """Use matplotlib's bundled DejaVu fonts so symbols such as → τ Δ ≈ render in the PDF."""
    global _FONTS_READY
    from pathlib import Path

    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    try:
        if not _FONTS_READY:
            pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(ttf / "DejaVuSans-Oblique.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVuMono", str(ttf / "DejaVuSansMono.ttf")))
            addMapping("DejaVu", 0, 0, "DejaVu")
            addMapping("DejaVu", 1, 0, "DejaVu-Bold")
            addMapping("DejaVu", 0, 1, "DejaVu-Oblique")
            addMapping("DejaVu", 1, 1, "DejaVu-Bold")
            _FONTS_READY = True
        return "DejaVu", "DejaVu-Bold", "DejaVuMono"
    except Exception:
        return "Helvetica", "Helvetica-Bold", "Courier"


def _styles():
    ss = getSampleStyleSheet()
    regular, bold, _ = _register_fonts()
    base = ParagraphStyle("body", parent=ss["BodyText"], fontName=regular, fontSize=9, leading=13, textColor=colors.HexColor(INK))
    return {
        "title": ParagraphStyle("t", parent=base, fontName=bold, fontSize=20, leading=24, spaceAfter=6),
        "h1": ParagraphStyle("h1", parent=base, fontName=bold, fontSize=13, leading=17, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base, fontName=bold, fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=4),
        "body": base,
        "small": ParagraphStyle("s", parent=base, fontSize=7.5, leading=10, textColor=colors.HexColor(INK2)),
        "bullet": ParagraphStyle("b", parent=base, leftIndent=12, bulletIndent=2),
        "cell": ParagraphStyle("c", parent=base, fontSize=7.5, leading=9.5),
    }


def _inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", t)
    # _italic_ only at word boundaries, so identifiers like model_name keep their underscores.
    t = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", rf"<font face='{_register_fonts()[2]}'>\1</font>", t)
    t = re.sub(r"\[([^\]]+)\]\((/[^)]+)\)", r"\1", t)
    return t


def markdown_to_flowables(md: str, st: dict) -> list:
    out = []
    for line in md.splitlines():
        s = line.rstrip()
        if not s.strip():
            out.append(Spacer(1, 3))
        elif s.startswith("### ") or s.startswith("## "):
            out.append(Paragraph(_inline(s.lstrip("# ")), st["h2"]))
        elif s.startswith("# "):
            out.append(Paragraph(_inline(s[2:]), st["h2"]))
        elif re.match(r"^\s*[-*] ", s):
            out.append(Paragraph(_inline(re.sub(r"^\s*[-*] ", "", s)), st["bullet"], bulletText="•"))
        elif s.startswith(">"):
            out.append(Paragraph("<i>" + _inline(s.lstrip("> ")) + "</i>", st["small"]))
        elif s.startswith("|"):
            out.append(Paragraph(_inline(s), st["small"]))
        else:
            out.append(Paragraph(_inline(s), st["body"]))
    return out


def _table(rows: list[list], st: dict, col_widths=None, header=True) -> Table:
    data = [[c if isinstance(c, Paragraph) else Paragraph(_inline(str(c)), st["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(AXIS)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f4f4f4")))
    t.setStyle(TableStyle(style))
    return t


def _fmt(v, nd=3):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _size(v):
    if v is None:
        return "–"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if v >= div:
            return f"{v / div:g}{unit}"
    return f"{v:g}"


# ------------------------------------------------------------------ report
def build_pdf(exp: Experiment, analysis: Analysis | None, recommendations_md: str) -> bytes:
    st = _styles()
    summ, stats = exp.summary, exp.statistics
    ds = exp.dataset
    metrics = summ["metrics_available"]
    story: list = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    story += [Paragraph("MetricLens Evaluation Report", st["title"]),
              Paragraph(_inline(f"{exp.name} · generated {now}"), st["small"]), Spacer(1, 10)]

    # 1. Overview
    trends = stats["trends"]
    ss = stats["sample_size"]
    story.append(Paragraph("1. Experiment overview", st["h1"]))
    story.append(_table([
        ["Item", "Value"],
        ["Experiment", f"{exp.name} (#{exp.id})"],
        ["Status", exp.status],
        ["Samples / models / tasks", f"{summ['n_samples']} / {summ['n_models']} / {summ['n_tasks']}"],
        ["Model ordering", trends["x_axis"]],
        ["Metrics", ", ".join(METRICS[m]["label"] for m in metrics)],
        ["Configuration", f"case-sensitive: {exp.config.get('case_sensitive')}, bootstrap resamples: {exp.config.get('n_resamples')}, "
                          f"CI level: {exp.config.get('ci_level')}, seed: {exp.config.get('seed')}"],
        ["Potential Metric-Induced Emergence warnings", str(len(trends["emergence_warnings"]))],
        ["Sample-size status", ss["overall_status"]],
    ], st, col_widths=[5 * cm, 11.5 * cm]))

    # 2. Dataset
    story.append(Paragraph("2. Dataset information", st["h1"]))
    story.append(_table([
        ["Item", "Value"],
        ["Name", ds.name], ["File", ds.filename], ["Source", "built-in demo (simulated data)" if ds.source == "demo" else "user upload"],
        ["Rows", str(ds.n_rows)], ["Columns", ", ".join(ds.columns)],
        ["Model sizes supplied", "yes" if ds.has_model_size else "no"],
        ["Probabilities supplied (Brier)", "yes" if ds.has_probability else "no"],
    ], st, col_widths=[5 * cm, 11.5 * cm]))
    if ds.warnings:
        story.append(Paragraph("Validation notes:", st["h2"]))
        story += [Paragraph(_inline(w), st["bullet"], bulletText="•") for w in ds.warnings]

    # 3. Models
    story.append(Paragraph("3. Models compared", st["h1"]))
    story.append(_table([["Model", "Size", "Samples"]] + [[m["model"], _size(m["model_size"]), str(m["n"])] for m in summ["models"]],
                        st, col_widths=[7 * cm, 4 * cm, 3 * cm]))

    # 4. Metric definitions
    story.append(Paragraph("4. Evaluation metrics", st["h1"]))
    story.append(_table([["Metric", "Better", "Definition"]] +
                        [[METRICS[m]["label"], METRICS[m]["direction"], METRICS[m]["definition"]] for m in metrics],
                        st, col_widths=[3.8 * cm, 1.6 * cm, 11.1 * cm]))

    # 5. Performance tables
    story.append(PageBreak())
    story.append(Paragraph("5. Performance", st["h1"]))
    ci = stats["confidence_intervals"]["models"]
    header = ["Model"] + [METRICS[m]["short"] for m in metrics]
    rows = [header]
    for m in summ["models"]:
        row = [m["model"]]
        for met in metrics:
            c = ci[m["model"]].get(met, {})
            row.append(Paragraph(f"{_fmt(c.get('mean'))}<br/><font size=6 color='#666666'>[{_fmt(c.get('lo'))}, "
                                 f"{_fmt(c.get('hi'))}]</font>", st["cell"]))
        rows.append(row)
    story.append(_table(rows, st))
    story.append(Paragraph(f"Values are means; brackets show {int(stats['confidence_intervals']['ci_level'] * 100)}% percentile "
                           f"bootstrap intervals ({stats['confidence_intervals']['n_resamples']} resamples).", st["small"]))
    story.append(Paragraph("By task (exact match / token accuracy)", st["h2"]))
    task_rows = [["Task"] + [m["model"] for m in summ["models"]]]
    for task in summ["tasks"]:
        vals = {r["model"]: r["metrics"] for r in summ["by_task"] if r["task"] == task}
        task_rows.append([task] + [f"{_fmt(vals.get(m['model'], {}).get('exact_match'), 2)} / {_fmt(vals.get(m['model'], {}).get('token_accuracy'), 2)}"
                                   for m in summ["models"]])
    story.append(_table(task_rows, st))

    # 6. Charts
    story.append(PageBreak())
    story.append(Paragraph("6. Charts", st["h1"]))
    for buf in (chart_metric_comparison(summ), chart_tasks(summ, "exact_match"), chart_tasks(summ, "token_accuracy")):
        story += [Image(buf, width=16.5 * cm, height=16.5 * cm * 0.44, kind="proportional"), Spacer(1, 6)]
    story.append(PageBreak())
    for buf in (chart_edit_distance(summ), chart_ci(summ, stats), chart_subsets(stats)):
        if buf:
            story += [Image(buf, width=16.5 * cm, height=16.5 * cm * 0.4, kind="proportional"), Spacer(1, 6)]

    # 7. Statistical findings
    story.append(PageBreak())
    story.append(Paragraph("7. Statistical findings", st["h1"]))
    story.append(Paragraph("Potential Metric-Induced Emergence", st["h2"]))
    if trends["emergence_warnings"]:
        for w in trends["emergence_warnings"]:
            block = [Paragraph(_inline(f"**{w['scope']}** — {METRICS[w['discontinuous_metric']]['label']} vs "
                                       f"{METRICS[w['continuous_metric']]['label']} (severity: {w['severity']})"), st["body"])]
            block += [Paragraph(_inline(s), st["bullet"], bulletText="•") for s in w["signals"]]
            story.append(KeepTogether(block))
        story.append(Paragraph("These warnings are heuristic screening signals. They indicate that the choice of metric may "
                               "contribute to an apparently sharp change; they neither prove nor disprove emergence.", st["small"]))
    else:
        story.append(Paragraph("No warnings were raised.", st["body"]))

    story.append(Paragraph("Trend shapes (all tasks pooled)", st["h2"]))
    pooled = trends["scopes"][0]
    story.append(_table([["Metric", "Shape", "Largest step share", "Net change", "R² vs x"]] +
                        [[METRICS[m]["label"], v["shape"], f"{v['max_step_share']:.0%}", _fmt(v["net_change"]), _fmt(v["r2_vs_x"], 2)]
                         for m, v in pooled["shapes"].items()], st))

    story.append(Paragraph("Sample size", st["h2"]))
    story.append(_table([["Model", "n", "Exact match", "Wilson 95%", "Min. detectable diff.", "Status"]] +
                        [[r["model"], str(r["n"]), _fmt(r["exact_match"]), f"{_fmt(r['wilson_95'][0])}–{_fmt(r['wilson_95'][1])}",
                          _fmt(r["min_detectable_difference"], 2), r["status"]] for r in ss["per_model"]], st))
    story += [Paragraph(_inline(n), st["bullet"], bulletText="•") for n in ss["notes"]]

    sens = stats["sensitivity"]
    story.append(Paragraph("Consecutive-model differences (bootstrap CI)", st["h2"]))
    step_rows = [["Step", "Exact match Δ [CI]", "Token acc. Δ [CI]", "Paired"]]
    for s in sens["consecutive_steps"]:
        em, ta = s["metrics"].get("exact_match", {}), s["metrics"].get("token_accuracy", {})
        step_rows.append([f"{s['from']} → {s['to']}",
                          f"{_fmt(em.get('diff'))} [{_fmt(em.get('lo'))}, {_fmt(em.get('hi'))}]",
                          f"{_fmt(ta.get('diff'))} [{_fmt(ta.get('lo'))}, {_fmt(ta.get('hi'))}]", "yes" if s["paired"] else "no"])
    story.append(_table(step_rows, st))
    story.append(Paragraph(_inline("Metrics disagree on the best model: **" + ("yes" if sens["metrics_disagree_on_winner"] else "no") + "**."), st["body"]))

    # 8. AI interpretation
    story.append(PageBreak())
    story.append(Paragraph("8. AI-generated interpretation", st["h1"]))
    if analysis:
        story.append(Paragraph(_inline(f"Generated by the MetricLens analysis agent ({analysis.provider}: {analysis.model}) on "
                                       f"{analysis.created_at:%Y-%m-%d %H:%M}. The agent reads computed results through read-only "
                                       "tools; it does not calculate or alter metrics. Verify important claims against the tables above."), st["small"]))
        story += markdown_to_flowables(analysis.content, st)
    else:
        story.append(Paragraph("Not included. Generate an analysis on the AI Analysis page to add it.", st["body"]))

    # 9. Limitations and recommendations
    story.append(Paragraph("9. Limitations and recommendations", st["h1"]))
    limits = [
        "Metrics compare generated answers with a single reference; valid paraphrases are scored as errors by exact match.",
        "Token-level metrics use a simple digit/word/punctuation tokenizer, not the models' own tokenizers.",
        "Trend shapes are judged from few models; the emergence check is a heuristic, not a hypothesis test.",
        "Confidence intervals treat test items as a random sample from the task distribution.",
        "Nothing here establishes that a model has, or lacks, a genuinely emergent ability.",
    ]
    if ds.source == "demo":
        limits.insert(0, "This report uses the built-in demo dataset, which contains simulated model outputs.")
    story += [Paragraph(_inline(t), st["bullet"], bulletText="•") for t in limits]
    story.append(Paragraph("Recommendations", st["h2"]))
    story += markdown_to_flowables(recommendations_md, st)

    buf = io.BytesIO()

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(_register_fonts()[0], 7)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(2 * cm, 1.2 * cm, f"MetricLens · {exp.name}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title=f"MetricLens report — {exp.name}", author="MetricLens").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def create_report(db: Session, exp: Experiment, include_ai_interpretation: bool = True, allow_generate: bool = True) -> Report:
    if exp.status != "completed":
        raise ValueError("Experiment has not completed.")
    analysis = None
    if include_ai_interpretation:
        analysis = db.execute(select(Analysis).where(Analysis.experiment_id == exp.id)
                              .order_by(Analysis.created_at.desc()).limit(1)).scalar_one_or_none()
        if analysis is None and allow_generate:
            from ..agent.agent import generate_analysis

            analysis = generate_analysis(db, exp)
    from ..agent.offline import recommendations
    from ..agent.tools import Toolbox

    recs = recommendations(Toolbox(db=db, experiment=exp))
    pdf = build_pdf(exp, analysis, recs)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"metriclens_experiment_{exp.id}_{stamp}.pdf"
    path = get_settings().reports_dir / filename
    path.write_bytes(pdf)
    rep = Report(experiment_id=exp.id, filename=filename, stored_path=str(path), size_bytes=len(pdf),
                 includes_ai_interpretation=analysis is not None)
    db.add(rep)
    db.commit()
    db.refresh(rep)
    return rep
