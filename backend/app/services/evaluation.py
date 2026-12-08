"""Scores every sample and aggregates the results per model and per model × task."""
from __future__ import annotations

import pandas as pd

from .metrics import CORE_METRICS, METRICS, score_sample

SAMPLE_COLUMNS = [
    "row_index", "model_name", "model_size", "task", "input", "expected_output", "generated_output", "probability",
    "exact_match", "sample_correct", "token_accuracy", "edit_distance", "edit_similarity", "ref_tokens", "gen_tokens",
]


def score_dataframe(df: pd.DataFrame, case_sensitive: bool = False) -> pd.DataFrame:
    """Score each row of a validated dataset. Returns one row per sample with all per-sample metrics."""
    records = []
    probs = df["probability_value"] if "probability_value" in df.columns else pd.Series([None] * len(df))
    sizes = df["model_size_value"] if "model_size_value" in df.columns else pd.Series([None] * len(df))
    for i, row in enumerate(df.itertuples(index=False)):
        p = probs.iloc[i]
        p = None if p is None or pd.isna(p) else float(p)
        s = score_sample(row.expected_output, row.generated_output, p, case_sensitive)
        size = sizes.iloc[i]
        records.append({
            "row_index": i,
            "model_name": row.model_name,
            "model_size": None if size is None or pd.isna(size) else float(size),
            "task": row.task,
            "input": row.input,
            "expected_output": row.expected_output,
            "generated_output": row.generated_output,
            "probability": p,
            "exact_match": s.exact_match,
            "sample_correct": s.sample_correct,
            "token_accuracy": s.token_accuracy,
            "edit_distance": s.edit_distance,
            "edit_similarity": s.edit_similarity,
            "ref_tokens": s.ref_tokens,
            "gen_tokens": s.gen_tokens,
        })
    return pd.DataFrame.from_records(records, columns=SAMPLE_COLUMNS)


def available_metrics(samples: pd.DataFrame) -> list[str]:
    metrics = list(CORE_METRICS)
    if "probability" in samples.columns and samples["probability"].notna().any():
        metrics.append("brier")
    return metrics


def with_brier(samples: pd.DataFrame) -> pd.DataFrame:
    """Add a per-sample brier column (NaN where no probability was supplied)."""
    out = samples.copy()
    p = pd.to_numeric(out["probability"], errors="coerce")
    out["brier"] = (p - out["exact_match"]) ** 2
    return out


def model_order(samples: pd.DataFrame) -> list[str]:
    """Models ordered by size when every model has one, otherwise by first appearance in the file."""
    if "model_size" not in samples.columns or "row_index" not in samples.columns:
        return samples["model_name"].drop_duplicates().tolist()
    first_seen = samples.drop_duplicates("model_name")[["model_name", "model_size", "row_index"]]
    if first_seen["model_size"].notna().all():
        first_seen = first_seen.sort_values(["model_size", "row_index"])
    else:
        first_seen = first_seen.sort_values("row_index")
    return first_seen["model_name"].tolist()


def _agg(group: pd.DataFrame, metrics: list[str]) -> dict:
    out = {}
    for m in metrics:
        col = group[m].dropna()
        out[m] = None if col.empty else float(col.mean())
    return out


def summarise(samples: pd.DataFrame) -> dict:
    samples = with_brier(samples)
    metrics = available_metrics(samples)
    order = model_order(samples)
    has_size = bool(samples["model_size"].notna().all())

    models = []
    for name in order:
        g = samples[samples["model_name"] == name]
        size = g["model_size"].iloc[0]
        models.append({
            "model": name,
            "model_size": None if pd.isna(size) else float(size),
            "n": int(len(g)),
            "metrics": _agg(g, metrics),
        })

    tasks = sorted(samples["task"].unique().tolist())
    by_task = []
    for task in tasks:
        for name in order:
            g = samples[(samples["task"] == task) & (samples["model_name"] == name)]
            if g.empty:
                continue
            by_task.append({"task": task, "model": name, "n": int(len(g)), "metrics": _agg(g, metrics)})

    best = {}
    for m in metrics:
        vals = [(r["model"], r["metrics"][m]) for r in models if r["metrics"][m] is not None]
        if not vals:
            continue
        pick = (min if METRICS[m]["direction"] == "lower" else max)(vals, key=lambda t: t[1])
        ties = [v[0] for v in vals if abs(v[1] - pick[1]) < 1e-12]
        best[m] = {"model": pick[0], "value": pick[1], "tied_with": [t for t in ties if t != pick[0]]}

    return {
        "n_samples": int(len(samples)),
        "n_models": len(order),
        "n_tasks": len(tasks),
        "model_order": order,
        "tasks": tasks,
        "has_model_size": has_size,
        "metrics_available": metrics,
        "models": models,
        "by_task": by_task,
        "best_by_metric": best,
    }
