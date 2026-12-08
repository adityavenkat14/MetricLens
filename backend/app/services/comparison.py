"""Model comparison: performance trends under each metric, metric sensitivity and the
"Potential Metric-Induced Emergence" check.

The emergence check is a heuristic screen, not a test. It flags cases where an all-or-nothing metric
(exact match, sample accuracy) changes abruptly across model scale while a partial-credit metric
(token accuracy, edit similarity) on the same data changes gradually — the pattern Schaeffer et al.
(2023) show can be produced by the choice of metric alone. A flag means "look closer", never
"emergence is false" and never "the model has an emergent ability".
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .evaluation import available_metrics, model_order, with_brier
from .metrics import METRICS
from .statistics import bootstrap_diff_ci, kendall_tau

DISCONTINUOUS = ["exact_match", "sample_correct"]
CONTINUOUS = ["token_accuracy", "edit_similarity"]

# Thresholds for the heuristic. Kept together so they are easy to find and document.
ABRUPT_SHARE = 0.45       # one step carries >= 45% of the total gain
GRADUAL_SHARE = 0.35      # no step carries more than 35% of the total gain
SHARE_GAP = 0.15          # discontinuous metric's largest step share exceeds the continuous one by this much
FLOOR = 0.05              # "near zero" for a 0–1 metric
HIDDEN_GAIN = 0.10        # continuous metric gain while the discontinuous metric sits at the floor
FLAT_RANGE = 0.03         # total change below this (0–1 metrics) counts as flat
MIN_POINTS = 4            # need at least 4 models for a shape judgement


def _oriented(values: list[float], metric: str) -> list[float]:
    return [-v for v in values] if METRICS[metric]["direction"] == "lower" else list(values)


def trend_shape(values: list[float], metric: str, x: list[float] | None) -> dict:
    """Describe how a metric changes across the ordered models."""
    k = len(values)
    vals = _oriented(values, metric)
    steps = np.diff(vals) if k > 1 else np.array([])
    pos_total = float(steps[steps > 0].sum()) if len(steps) else 0.0
    rng_abs = float(max(values) - min(values)) if k else 0.0
    if metric == "edit_distance":
        scale = max(abs(values[0]), 1e-9) if k else 1.0
        flat = rng_abs / scale < 0.05
    else:
        flat = rng_abs < FLAT_RANGE
    max_step_idx = int(np.argmax(steps)) if len(steps) else None
    max_share = float(steps[max_step_idx] / pos_total) if pos_total > 0 and max_step_idx is not None else 0.0
    r2 = None
    if x is not None and k >= 3 and np.std(x) > 0 and np.std(values) > 0:
        r = np.corrcoef(x, values)[0, 1]
        r2 = float(r * r)
    if k < MIN_POINTS:
        shape = "too_few_points"
    elif flat:
        shape = "flat"
    elif max_share >= ABRUPT_SHARE:
        shape = "abrupt"
    elif max_share <= GRADUAL_SHARE:
        shape = "gradual"
    else:
        shape = "mixed"
    first, last = vals[0], vals[-1]
    span = last - first
    norm = [((v - first) / span) if abs(span) > 1e-12 else 0.0 for v in vals]
    return {
        "metric": metric,
        "values": values,
        "normalized": norm,
        "max_step_share": max_share,
        "max_step_between": [max_step_idx, max_step_idx + 1] if max_step_idx is not None else None,
        "net_change": float(values[-1] - values[0]) if k else 0.0,
        "monotonic": bool(np.all(steps >= -1e-9)) if len(steps) else True,
        "r2_vs_x": r2,
        "shape": shape,
    }


def analyze_trends(samples: pd.DataFrame) -> dict:
    """Trend shapes for every metric, overall and per task, plus emergence warnings."""
    samples = with_brier(samples)
    metrics = [m for m in available_metrics(samples) if m != "brier"]
    order = model_order(samples)
    has_size = bool(samples["model_size"].notna().all())
    sizes = samples.drop_duplicates("model_name").set_index("model_name")["model_size"]
    x = [math.log10(float(sizes[m])) for m in order] if has_size else list(range(len(order)))
    scopes = [("All tasks", samples)] + [(t, g) for t, g in samples.groupby("task", sort=True)]

    results = []
    warnings = []
    for scope, g in scopes:
        means = g.groupby("model_name")[metrics].mean()
        present = [m for m in order if m in means.index]
        if len(present) < 2:
            continue
        xs = [x[order.index(m)] for m in present]
        shapes = {met: trend_shape([float(means.loc[m, met]) for m in present], met, xs) for met in metrics}
        results.append({"scope": scope, "models": present, "x": xs, "shapes": shapes})
        warnings += _emergence_check(scope, present, shapes, has_size)

    return {
        "x_axis": "log10(model_size)" if has_size else "model order (no numeric scale)",
        "has_model_size": has_size,
        "model_order": order,
        "scopes": results,
        "emergence_warnings": warnings,
        "thresholds": {
            "abrupt_step_share": ABRUPT_SHARE, "gradual_step_share": GRADUAL_SHARE, "share_gap": SHARE_GAP,
            "floor": FLOOR, "hidden_gain": HIDDEN_GAIN, "min_models": MIN_POINTS,
        },
    }


def _emergence_check(scope: str, models: list[str], shapes: dict, has_size: bool) -> list[dict]:
    out = []
    if len(models) < MIN_POINTS:
        return out
    for d in DISCONTINUOUS:
        for c in CONTINUOUS:
            sd, sc = shapes.get(d), shapes.get(c)
            if not sd or not sc or sd["net_change"] <= FLAT_RANGE:
                continue
            signals = []
            if sd["max_step_share"] >= ABRUPT_SHARE - 0.05 and sd["max_step_share"] - sc["max_step_share"] >= SHARE_GAP:
                i, j = sd["max_step_between"]
                signals.append(
                    f"{METRICS[d]['label']} gains {sd['max_step_share']:.0%} of its total improvement in one step "
                    f"({models[i]} → {models[j]}), while {METRICS[c]['label']}'s largest step is {sc['max_step_share']:.0%}."
                )
            # Floor effect: discontinuous metric stuck near zero while the continuous one improves.
            floor_run = 0
            for v in sd["values"]:
                if v <= FLOOR:
                    floor_run += 1
                else:
                    break
            if floor_run >= 2:
                hidden = sc["values"][floor_run - 1] - sc["values"][0]
                if hidden >= HIDDEN_GAIN:
                    signals.append(
                        f"{METRICS[d]['label']} stays at or below {FLOOR:.0%} for the first {floor_run} models while "
                        f"{METRICS[c]['label']} already rises by {hidden:.2f} over those models."
                    )
            # Shape mismatch at the midpoint of the curve.
            mid = len(models) // 2
            if sd["normalized"][mid] <= 0.3 and sc["normalized"][mid] >= 0.45:
                signals.append(
                    f"Halfway along the model sequence, {METRICS[d]['label']} has realised {sd['normalized'][mid]:.0%} of its "
                    f"total gain versus {sc['normalized'][mid]:.0%} for {METRICS[c]['label']}."
                )
            if not signals:
                continue
            out.append({
                "scope": scope,
                "discontinuous_metric": d,
                "continuous_metric": c,
                "severity": "high" if len(signals) >= 2 else "moderate",
                "signals": signals,
                "title": "Potential Metric-Induced Emergence",
                "message": (
                    f"Under {METRICS[d]['label']} the improvement looks sharp, but {METRICS[c]['label']} on the same "
                    f"outputs changes more gradually. The apparent jump may be caused partly by the all-or-nothing metric. "
                    f"This is a screening signal, not proof that emergence is absent."
                ),
                "x_axis": "log10(model_size)" if has_size else "model order (no numeric scale; step sizes between versions are unknown)",
            })
    # Keep one warning per scope: the pair with the most signals (exact match preferred on ties).
    # Other all-or-nothing metrics showing the same pattern are listed in `also_affects`.
    best: dict[str, dict] = {}
    for w in out:
        cur = best.get(w["scope"])
        if cur is None or len(w["signals"]) > len(cur["signals"]):
            if cur is not None:
                w.setdefault("also_affects", []).extend(cur.get("also_affects", []) + [cur["discontinuous_metric"]])
            best[w["scope"]] = w
        else:
            cur.setdefault("also_affects", []).append(w["discontinuous_metric"])
    for w in best.values():
        w["also_affects"] = sorted(set(w.get("also_affects", [])) - {w["discontinuous_metric"]})
    return list(best.values())


def metric_sensitivity(samples: pd.DataFrame, n_resamples: int = 1000, ci_level: float = 0.95, seed: int = 11) -> dict:
    """Do the metrics agree on ranking, and how large/significant is each step between consecutive models?"""
    samples = with_brier(samples)
    metrics = available_metrics(samples)
    order = model_order(samples)
    means = samples.groupby("model_name")[metrics].mean().loc[order]

    rankings = {}
    winners = {}
    for m in metrics:
        col = means[m].dropna()
        if col.empty:
            continue
        asc = METRICS[m]["direction"] == "lower"
        ranked = col.sort_values(ascending=asc)
        rankings[m] = ranked.index.tolist()
        winners[m] = ranked.index[0]

    agreement = []
    for i, a in enumerate(metrics):
        for b in metrics[i + 1:]:
            if a not in rankings or b not in rankings:
                continue
            common = [m for m in order if not (pd.isna(means.loc[m, a]) or pd.isna(means.loc[m, b]))]
            va = _oriented([float(means.loc[m, a]) for m in common], a)
            vb = _oriented([float(means.loc[m, b]) for m in common], b)
            agreement.append({"metric_a": a, "metric_b": b, "kendall_tau": kendall_tau(va, vb),
                              "same_winner": winners.get(a) == winners.get(b)})

    rng = np.random.default_rng(seed)
    steps = []
    for prev, nxt in zip(order, order[1:]):
        ga = samples[samples["model_name"] == prev]
        gb = samples[samples["model_name"] == nxt]
        key = ["task", "input", "expected_output"]
        merged = ga.merge(gb, on=key, suffixes=("_a", "_b"))
        paired = len(merged) >= 0.8 * max(len(ga), len(gb)) and merged.duplicated(key).sum() == 0
        row = {"from": prev, "to": nxt, "paired": paired, "metrics": {}}
        for m in metrics:
            if paired:
                a, b = merged[f"{m}_a"].to_numpy(float), merged[f"{m}_b"].to_numpy(float)
                mask = ~(np.isnan(a) | np.isnan(b))
                a, b = a[mask], b[mask]
            else:
                a, b = ga[m].dropna().to_numpy(float), gb[m].dropna().to_numpy(float)
            if len(a) == 0 or len(b) == 0:
                continue
            ci = bootstrap_diff_ci(a, b, n_resamples, ci_level, rng, paired)
            base = float(a.mean())
            improved = ci["diff"] < 0 if METRICS[m]["direction"] == "lower" else ci["diff"] > 0
            ci.update({"relative_change": (ci["diff"] / abs(base)) if abs(base) > 1e-9 else None,
                       "direction": "better" if improved else ("worse" if ci["diff"] != 0 else "same")})
            row["metrics"][m] = ci
        steps.append(row)

    # Brier measures calibration of supplied confidences, not answer quality, so it is left out of this check.
    quality_winners = {winners[m] for m in winners if m != "brier"}
    return {
        "winners": winners,
        "rankings": rankings,
        "rank_agreement": agreement,
        "metrics_disagree_on_winner": len(quality_winners) > 1,
        "disagreement_basis": "answer-quality metrics (Brier excluded)",
        "consecutive_steps": steps,
    }


def compare_models(summary: dict, metrics: list[str] | None = None) -> dict:
    """Compact comparison table for the agent and the report."""
    metrics = metrics or summary["metrics_available"]
    table = []
    for row in summary["models"]:
        table.append({"model": row["model"], "model_size": row["model_size"], "n": row["n"],
                      **{m: row["metrics"].get(m) for m in metrics}})
    return {"metrics": metrics, "table": table, "best_by_metric": {m: summary["best_by_metric"].get(m) for m in metrics}}
