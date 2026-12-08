"""Statistical analysis: bootstrap confidence intervals, sample-size checks, variability, subset stability.

All randomness goes through a seeded numpy Generator so every result is reproducible.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from .evaluation import available_metrics, model_order, with_brier
from .metrics import METRICS

Z95 = 1.959963984540054


def bootstrap_mean_ci(values: np.ndarray, n_resamples: int, ci_level: float, rng: np.random.Generator) -> dict:
    """Percentile bootstrap CI of the mean. Works in chunks so memory stays bounded."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "se": None, "n": 0}
    mean = float(values.mean())
    if n == 1:
        return {"mean": mean, "lo": mean, "hi": mean, "se": 0.0, "n": 1}
    chunk = max(1, min(n_resamples, int(2e6 // n)))
    means = np.empty(n_resamples)
    done = 0
    while done < n_resamples:
        k = min(chunk, n_resamples - done)
        idx = rng.integers(0, n, size=(k, n))
        means[done:done + k] = values[idx].mean(axis=1)
        done += k
    alpha = (1 - ci_level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return {"mean": mean, "lo": float(lo), "hi": float(hi), "se": float(means.std(ddof=1)), "n": n}


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_resamples: int, ci_level: float,
                      rng: np.random.Generator, paired: bool) -> dict:
    """CI for mean(b) - mean(a). Paired resampling when a[i] and b[i] are the same test item."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        d = b - a
        r = bootstrap_mean_ci(d, n_resamples, ci_level, rng)
        diff, lo, hi = r["mean"], r["lo"], r["hi"]
    else:
        ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
        ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
        ds = b[ib].mean(axis=1) - a[ia].mean(axis=1)
        alpha = (1 - ci_level) / 2
        diff = float(b.mean() - a.mean())
        lo, hi = (float(x) for x in np.quantile(ds, [alpha, 1 - alpha]))
    return {"diff": diff, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0), "paired": paired}


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def confidence_intervals(samples: pd.DataFrame, n_resamples: int = 2000, ci_level: float = 0.95,
                         seed: int = 42, by_task: bool = True) -> dict:
    samples = with_brier(samples)
    metrics = available_metrics(samples)
    rng = np.random.default_rng(seed)
    out: dict = {"n_resamples": n_resamples, "ci_level": ci_level, "seed": seed, "method": "percentile bootstrap",
                 "models": {}, "by_task": []}
    for model in model_order(samples):
        g = samples[samples["model_name"] == model]
        out["models"][model] = {m: bootstrap_mean_ci(g[m].to_numpy(), n_resamples, ci_level, rng) for m in metrics}
        s = int(g["exact_match"].sum())
        lo, hi = wilson_interval(s, len(g))
        out["models"][model]["exact_match"]["wilson"] = [lo, hi]
    if by_task:
        for (task, model), g in samples.groupby(["task", "model_name"], sort=False):
            out["by_task"].append({
                "task": task, "model": model, "n": int(len(g)),
                "metrics": {m: bootstrap_mean_ci(g[m].to_numpy(), n_resamples, ci_level, rng) for m in metrics},
            })
    return out


def sample_size_analysis(samples: pd.DataFrame, target_margin: float = 0.05) -> dict:
    """How much the sample size limits what can be concluded, per model and per model × task."""
    rows = []
    for (model, task), g in samples.groupby(["model_name", "task"], sort=False):
        rows.append(_size_row(g, model, task, target_margin))
    per_model = [_size_row(samples[samples["model_name"] == m], m, None, target_margin) for m in model_order(samples)]

    counts = samples.groupby("model_name").size()
    min_n = int(counts.min())
    statuses = [r["status"] for r in per_model + rows]
    overall = "insufficient" if "insufficient" in statuses[: len(per_model)] else (
        "limited" if any(s != "adequate" for s in statuses) else "adequate")
    notes = []
    if any(r["exact_match"] == 0 for r in rows):
        notes.append("Some model × task cells have 0% exact match. A 0% estimate on n items only shows the true rate is "
                     "probably below 3/n (rule of three) — it is not evidence that the ability is absent.")
    if min_n < 100:
        notes.append(f"The smallest model has {min_n} samples: differences under about "
                     f"{_mde(0.5, min_n):.0%} in accuracy cannot be reliably detected between two models.")
    return {"target_margin": target_margin, "overall_status": overall, "per_model": per_model,
            "per_model_task": rows, "notes": notes}


def _mde(p: float, n: int, alpha_z: float = Z95, power_z: float = 0.8416) -> float:
    """Minimum detectable difference in a proportion between two independent groups of size n."""
    p = min(max(p, 0.05), 0.95)
    return (alpha_z + power_z) * math.sqrt(2 * p * (1 - p) / max(n, 1))


def _size_row(g: pd.DataFrame, model: str, task: str | None, target_margin: float) -> dict:
    n = int(len(g))
    em = float(g["exact_match"].mean()) if n else 0.0
    successes = int(g["exact_match"].sum())
    lo, hi = wilson_interval(successes, n)
    half_width = (hi - lo) / 2
    p_plan = em if 0.05 < em < 0.95 else 0.5
    required = math.ceil(Z95 ** 2 * p_plan * (1 - p_plan) / target_margin ** 2)
    status = "insufficient" if n < 30 else ("limited" if half_width > 0.10 else "adequate")
    return {
        "model": model, "task": task, "n": n, "exact_match": em,
        "resolution": 1 / n if n else None,
        "wilson_95": [lo, hi], "half_width": half_width,
        "zero_success_upper_bound": (3 / n if successes == 0 and n else None),
        "required_n_for_margin": required,
        "min_detectable_difference": _mde(p_plan, n),
        "status": status,
    }


def variability(samples: pd.DataFrame) -> dict:
    samples = with_brier(samples)
    metrics = available_metrics(samples)
    out = {}
    for model in model_order(samples):
        g = samples[samples["model_name"] == model]
        task_means = g.groupby("task")[metrics].mean()
        out[model] = {}
        for m in metrics:
            col = g[m].dropna()
            mean = float(col.mean()) if len(col) else None
            sd = float(col.std(ddof=1)) if len(col) > 1 else 0.0
            out[model][m] = {
                "mean": mean,
                "sample_sd": sd,
                "standard_error": sd / math.sqrt(len(col)) if len(col) > 1 else None,
                "task_sd": float(task_means[m].std(ddof=1)) if len(task_means) > 1 else None,
                "task_min": float(task_means[m].min()) if len(task_means) else None,
                "task_max": float(task_means[m].max()) if len(task_means) else None,
                "cv": (sd / abs(mean)) if mean not in (None, 0) else None,
            }
    return out


def subset_stability(samples: pd.DataFrame, metrics: list[str] | None = None,
                     fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0),
                     n_draws: int = 200, seed: int = 7) -> dict:
    """Re-estimate each metric on random subsets (without replacement) of each model's samples.

    Shows how much the estimate, and which model looks best, depend on how many test items are used.
    """
    samples = with_brier(samples)
    metrics = metrics or [m for m in available_metrics(samples) if m != "brier"]
    rng = np.random.default_rng(seed)
    order = model_order(samples)
    groups = {m: samples[samples["model_name"] == m] for m in order}
    result: dict = {"fractions": list(fractions), "n_draws": n_draws, "seed": seed, "metrics": {}}
    for metric in metrics:
        higher = METRICS[metric]["direction"] == "higher"
        per_fraction = []
        full_values = {m: float(groups[m][metric].mean()) for m in order}
        full_best = (max if higher else min)(full_values, key=full_values.get)
        for frac in fractions:
            estimates = {}
            draws = np.empty((len(order), n_draws))
            for i, model in enumerate(order):
                vals = groups[model][metric].to_numpy(dtype=float)
                k = max(1, int(round(frac * len(vals))))
                if k >= len(vals):
                    draws[i, :] = vals.mean()
                else:
                    # argsort of random keys = random subset without replacement, vectorised over draws.
                    keys = rng.random((n_draws, len(vals)))
                    idx = np.argpartition(keys, k - 1, axis=1)[:, :k]
                    draws[i, :] = vals[idx].mean(axis=1)
                estimates[model] = {
                    "n": k,
                    "mean": float(draws[i].mean()),
                    "p05": float(np.quantile(draws[i], 0.05)),
                    "p95": float(np.quantile(draws[i], 0.95)),
                    "sd": float(draws[i].std(ddof=1)) if n_draws > 1 else 0.0,
                }
            winners = draws.argmax(axis=0) if higher else draws.argmin(axis=0)
            per_fraction.append({
                "fraction": frac,
                "models": estimates,
                "winner_agreement": float(np.mean([order[w] == full_best for w in winners])),
            })
        result["metrics"][metric] = {"full_data_best": full_best, "by_fraction": per_fraction}
    return result


def kendall_tau(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    tau, _ = sps.kendalltau(x, y)
    return None if tau is None or np.isnan(tau) else float(tau)
