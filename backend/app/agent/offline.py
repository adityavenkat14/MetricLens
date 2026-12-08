"""Offline analyst: used when no LLM API key is configured.

It chooses tools by keyword, calls them through the same Toolbox as the LLM agent, and writes a templated
answer from the tool outputs only. It never invents numbers and is labelled as rule-based in the UI.
"""
from __future__ import annotations

import re

from ..services.metrics import METRICS
from .tools import Toolbox

HEADER = "_Offline analyst: a rule-based summary written from MetricLens tool outputs (no LLM was used)._\n\n"


def _f(v, pct=False):
    if v is None:
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _label(m):
    return METRICS[m]["label"]


def run_offline(tb: Toolbox, message: str, mode: str) -> str:
    if mode == "analysis":
        return HEADER + full_analysis(tb)
    q = message.lower()
    parts: list[str] = []
    intents = {
        "report": bool(re.search(r"\b(report|pdf)\b", q)),
        "trend": bool(re.search(r"emerg|jump|sharp|abrupt|gradual|trend|scal|exact match|better under|improv", q)),
        "size": bool(re.search(r"sample|size|enough|data ?set|confiden|interval|uncertain|significan|large enough", q)),
        "metric": bool(re.search(r"which metric|what metric|should i (use|consider)|choose|metric (should|to use)", q)),
        "next": bool(re.search(r"next|further|additional|more experiment|what (else|experiments)", q)),
        "examples": bool(re.search(r"example|fail|wrong|mistake|error", q)),
        "research": bool(re.search(r"paper|research|literature|mirage|schaeffer|why", q)),
    }
    if not any(intents.values()):
        intents["trend"] = True
        intents["metric"] = True

    cmp = tb.run("compare_models", {})
    if intents["metric"] or intents["trend"] or intents["next"]:
        parts.append("## From your experiment\n" + best_section(cmp) + "\n" + disagreement_section(cmp))
    if intents["trend"] or intents["next"]:
        parts.append("## Gradual or abrupt?\n" + trend_section(tb.run("analyze_performance_trends", {})))
    if intents["size"] or intents["next"]:
        parts.append("## Sample size and uncertainty\n" + size_section(tb.run("analyze_sample_size", {}),
                                                                      tb.run("calculate_confidence_intervals", {"metric": "exact_match"})))
    if intents["examples"]:
        models = cmp["table"]
        ex = tb.run("get_sample_examples", {"model": models[0]["model"], "only_incorrect": True, "limit": 3})
        parts.append("## Example errors (" + models[0]["model"] + ")\n" + examples_section(ex))
    if intents["metric"]:
        parts.append("## Which metric to consider\n" + metric_advice(cmp))
    if intents["next"]:
        parts.append("## Recommended further experiments\n" + recommendations(tb))
    if intents["research"] or intents["metric"] or intents["trend"]:
        query = message if len(message) > 15 else "metric choice and emergent abilities"
        parts.append("## From the research literature\n" + research_section(tb.run("retrieve_research_context", {"query": query, "k": 3})))
    if intents["report"]:
        rep = tb.run("generate_experiment_report", {"include_ai_interpretation": True})
        if "error" in rep:
            parts.append(f"Report generation failed: {rep['error']}")
        else:
            parts.append(f"## Report\nA PDF report was generated: [{rep['filename']}]({rep['download_url']}).")
    return HEADER + "\n\n".join(parts)


def full_analysis(tb: Toolbox) -> str:
    cmp = tb.run("compare_models", {})
    tr = tb.run("analyze_performance_trends", {})
    ss = tb.run("analyze_sample_size", {})
    ci = tb.run("calculate_confidence_intervals", {"metric": "exact_match"})
    lit1 = tb.run("retrieve_research_context", {"query": "nonlinear or discontinuous metrics such as exact match create apparent emergent abilities", "k": 2})
    lit2 = tb.run("retrieve_research_context", {"query": "insufficient resolution small test set increasing amount of test data", "k": 2})
    return "\n\n".join([
        "## Best model under each metric\n" + best_section(cmp),
        "## Do the metrics lead to different conclusions?\n" + disagreement_section(cmp),
        "## Gradual or abrupt improvement?\n" + trend_section(tr),
        "## How much does dataset size limit confidence?\n" + size_section(ss, ci),
        "## Conclusions supported by the evidence\n" + conclusions(cmp, tr, ss),
        "## Recommended further experiments\n" + recommendations(tb, tr, ss),
        "## From the research literature\n" + research_section({"passages": lit1["passages"] + lit2["passages"]}),
    ])


def best_section(cmp: dict) -> str:
    lines = []
    for m, best in cmp["best_by_metric"].items():
        if not best:
            continue
        better = "lower is better" if METRICS[m]["direction"] == "lower" else "higher is better"
        tie = f" (tied with {', '.join(best['tied_with'])})" if best.get("tied_with") else ""
        lines.append(f"- **{_label(m)}** ({better}): {best['model']} — {_f(best['value'])}{tie}")
    return "\n".join(lines)


def disagreement_section(cmp: dict) -> str:
    quality = {m: v for m, v in cmp["winners"].items() if m != "brier"}
    if cmp.get("metrics_disagree_on_winner"):
        w = ", ".join(f"{_label(m)} → {v}" for m, v in quality.items())
        out = f"The answer-quality metrics **disagree** on which model is best: {w}."
    else:
        winner = next(iter(quality.values()), "n/a")
        out = f"All answer-quality metrics pick the same best model ({winner})."
    taus = [a["kendall_tau"] for a in cmp.get("rank_agreement", [])
            if a["kendall_tau"] is not None and "brier" not in (a["metric_a"], a["metric_b"])]
    if taus and abs(max(taus) - min(taus)) < 1e-9:
        out += f" Kendall's τ between the metrics' model rankings is {taus[0]:.2f} for every pair."
    elif taus:
        out += f" Kendall's τ between the metrics' model rankings ranges from {min(taus):.2f} to {max(taus):.2f}."
    if "brier" in cmp["winners"]:
        out += (f" The Brier score, which measures how well the supplied confidences are calibrated rather than answer "
                f"quality, favours {cmp['winners']['brier']}.")
    steps = cmp.get("consecutive_steps", [])
    sig = []
    for s in steps:
        em = s["metrics"].get("exact_match")
        ta = s["metrics"].get("token_accuracy")
        if em and ta:
            sig.append(f"- {s['from']} → {s['to']}: exact match {em['diff']:+.3f} "
                       f"[{em['lo']:+.3f}, {em['hi']:+.3f}], token accuracy {ta['diff']:+.3f} [{ta['lo']:+.3f}, {ta['hi']:+.3f}]"
                       + ("" if em["excludes_zero"] else " — exact-match change not distinguishable from zero"))
    if sig:
        out += "\n\nChange between consecutive models (bootstrap CI):\n" + "\n".join(sig)
    return out


def _peak_note(shape: dict, models: list[str]) -> str:
    """For a curve that does not rise all the way, say where it peaks (higher-is-better metrics)."""
    v = shape["values"]
    if shape.get("monotonic", True) or len(v) < 3:
        return ""
    i = max(range(len(v)), key=lambda k: v[k])
    if i == len(v) - 1:
        return " (not monotonic)"
    return f" (not monotonic: peaks at {models[i]} with {_f(v[i])}, then falls)"


def trend_section(tr: dict) -> str:
    lines = [f"Models are ordered by {tr['x_axis']}."]
    for s in tr["scopes"]:
        sh = s["shapes"]
        em, ta = sh.get("exact_match"), sh.get("token_accuracy")
        if not em or not ta:
            continue
        lines.append(f"- **{s['scope']}**: exact match is *{em['shape']}* (largest single step carries "
                     f"{em['max_step_share']:.0%} of the gain; {_f(em['values'][0])} → {_f(em['values'][-1])})"
                     f"{_peak_note(em, s['models'])}, token accuracy is "
                     f"*{ta['shape']}* ({ta['max_step_share']:.0%}; {_f(ta['values'][0])} → {_f(ta['values'][-1])})"
                     f"{_peak_note(ta, s['models'])}.")
    if tr["emergence_warnings"]:
        lines.append("")
        lines.append(f"**Potential Metric-Induced Emergence** flagged in {len(tr['emergence_warnings'])} scope(s):")
        for w in tr["emergence_warnings"]:
            lines.append(f"- {w['scope']} ({w['severity']}): " + " ".join(w["signals"]))
        lines.append("These are screening signals: the sharp-looking jump coincides with smooth improvement under a "
                     "partial-credit metric. They do not prove or disprove emergence.")
    else:
        lines.append("No Potential Metric-Induced Emergence warnings were raised.")
    if not tr.get("has_model_size"):
        lines.append("No numeric model sizes were supplied, so no scaling relationship is assumed; steps are between versions.")
    return "\n".join(lines)


def size_section(ss: dict, ci: dict) -> str:
    lines = [f"Overall sample-size status: **{ss['overall_status']}**."]
    for r in ss["per_model"]:
        c = ci["models"].get(r["model"], {}).get("exact_match", {})
        lines.append(f"- {r['model']}: n = {r['n']}, exact match {_f(c.get('mean'))} "
                     f"(95% bootstrap CI {_f(c.get('lo'))}–{_f(c.get('hi'))}), "
                     f"smallest detectable difference vs another model ≈ {r['min_detectable_difference']:.2f}")
    zero = [r for r in ss["per_model_task"] if r["zero_success_upper_bound"] is not None]
    for r in zero[:4]:
        lines.append(f"- {r['model']} on {r['task']}: 0 of {r['n']} exact matches — the true rate could still be up to "
                     f"≈{r['zero_success_upper_bound']:.2f} (rule of three).")
    stab = ss.get("subset_winner_stability", {}).get("exact_match")
    if stab:
        agree = stab["winner_agreement_by_fraction"]
        lines.append(f"- On random 10% subsets, the best exact-match model matches the full-data winner in "
                     f"{agree.get('0.1', 0):.0%} of draws; at 50% in {agree.get('0.5', 0):.0%}.")
    lines += [f"- {n}" for n in ss.get("notes", [])]
    return "\n".join(lines)


def conclusions(cmp: dict, tr: dict, ss: dict) -> str:
    out = []
    winners = set(cmp["winners"].get(m) for m in ("exact_match", "token_accuracy", "edit_similarity") if m in cmp["winners"])
    if len(winners) == 1:
        out.append(f"- {winners.pop()} performs best under every answer-quality metric.")
    else:
        out.append("- The ranking of models depends on the metric; report several metrics side by side.")
    if tr["emergence_warnings"]:
        scopes = ", ".join(sorted({w["scope"] for w in tr["emergence_warnings"]}))
        out.append(f"- In {scopes}, the abrupt-looking gains under all-or-nothing metrics are accompanied by gradual "
                   "per-token improvement. This is consistent with steady underlying improvement with scale; on its own, "
                   "the evidence does not indicate a sudden new capability (nor does it rule one out).")
    out.append("- These results describe these models on this test set only; they do not establish that any model has "
               "(or lacks) an emergent ability.")
    if ss["overall_status"] != "adequate":
        out.append(f"- Sample size is **{ss['overall_status']}**: treat small differences between neighbouring models with caution.")
    return "\n".join(out)


def recommendations(tb: Toolbox, tr: dict | None = None, ss: dict | None = None) -> str:
    tr = tr or tb.run("analyze_performance_trends", {})
    ss = ss or tb.run("analyze_sample_size", {})
    recs = []
    if tr["emergence_warnings"]:
        recs.append("Report continuous metrics (token accuracy, edit similarity) alongside exact match for the flagged tasks.")
        recs.append("Add intermediate model sizes around the largest jump to see whether the curve is smooth when sampled densely.")
    worst = max(ss["per_model_task"], key=lambda r: r["half_width"]) if ss["per_model_task"] else None
    if worst and worst["half_width"] > 0.05:
        recs.append(f"Increase test items: {worst['model']} on {worst['task']} has a ±{worst['half_width']:.2f} interval; "
                    f"about {worst['required_n_for_margin']} items per cell would give a ±0.05 margin.")
    if any(r["zero_success_upper_bound"] for r in ss["per_model_task"]):
        recs.append("For cells at 0% exact match, add more items to raise resolution before concluding the ability is absent.")
    if not tr.get("has_model_size"):
        recs.append("Supply model_size to enable scaling-trend analysis.")
    if "brier" not in tb.summary.get("metrics_available", []):
        recs.append("Log each model's probability for its answer to evaluate calibration with the Brier score.")
    recs.append("Repeat the evaluation with a different seed or a held-out set of items to check that the conclusions replicate.")
    return "\n".join(f"- {r}" for r in recs)


def metric_advice(cmp: dict) -> str:
    return ("- Use **exact match** when only a fully correct answer is useful (e.g. arithmetic results, code that must run), "
            "but expect it to hide partial progress.\n"
            "- Use **token-level accuracy** or **edit similarity** to track gradual improvement and to compare models "
            "that are all below the exact-match threshold.\n"
            "- Use **average edit distance** within a single task where answer lengths are similar.\n"
            "- Use the **Brier score** only when the model's own probabilities are recorded.\n"
            "- When metrics disagree, report them together rather than picking the one that looks best.")


def examples_section(ex: dict) -> str:
    if not ex.get("examples"):
        return "No incorrect examples found."
    return "\n".join(f"- {e['task']}: token accuracy {e['token_accuracy']:.2f}, edit distance {e['edit_distance']:.0f}\n  "
                     f"`{e['item'].replace(chr(10), ' | ')[:300]}`" for e in ex["examples"])


def research_section(lit: dict) -> str:
    if "error" in lit:
        return f"The knowledge base is unavailable: {lit['error']}"
    seen, lines = set(), []
    for p in lit.get("passages", []):
        if p["citation"] in seen:
            continue
        seen.add(p["citation"])
        text = re.sub(r"</?research_passage>", "", p["text"])
        snippet = text[:260].rsplit(" ", 1)[0] + "…"
        lines.append(f"- “{snippet}” [{p['citation']}]")
    return "\n".join(lines) or "No relevant passages found."
