"""Runs an evaluation end to end and stores the computed results.

Results (summary + statistics + per-sample scores) are written once, by this code. Nothing else — in particular
not the LLM agent — has a write path to them.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Dataset, Experiment, SampleResult
from .comparison import analyze_trends, metric_sensitivity
from .evaluation import SAMPLE_COLUMNS, score_dataframe, summarise
from .ingest import validate_csv
from .statistics import confidence_intervals, sample_size_analysis, subset_stability, variability

DEFAULT_CONFIG = {"case_sensitive": False, "n_resamples": 2000, "ci_level": 0.95, "seed": 42, "tasks": None}


def jsonable(obj):
    """Recursively convert numpy types and NaN/inf to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def normalise_config(config: dict | None) -> dict:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    cfg["case_sensitive"] = bool(cfg["case_sensitive"])
    cfg["n_resamples"] = int(min(max(int(cfg["n_resamples"]), 200), 10000))
    cfg["ci_level"] = float(min(max(float(cfg["ci_level"]), 0.8), 0.99))
    cfg["seed"] = int(cfg["seed"])
    if cfg.get("tasks"):
        cfg["tasks"] = [str(t) for t in cfg["tasks"]][:200]
    else:
        cfg["tasks"] = None
    return cfg


def load_dataset_frame(dataset: Dataset) -> pd.DataFrame:
    s = get_settings()
    raw = Path(dataset.stored_path).read_bytes()
    parsed = validate_csv(raw, dataset.filename, max_bytes=int(s.max_upload_mb * 1e6), max_rows=s.max_rows,
                          max_field_chars=s.max_field_chars)
    return parsed.df


def compute_statistics(samples: pd.DataFrame, cfg: dict) -> dict:
    return jsonable({
        "confidence_intervals": confidence_intervals(samples, cfg["n_resamples"], cfg["ci_level"], cfg["seed"]),
        "sample_size": sample_size_analysis(samples),
        "variability": variability(samples),
        "trends": analyze_trends(samples),
        "sensitivity": metric_sensitivity(samples, n_resamples=min(cfg["n_resamples"], 2000),
                                          ci_level=cfg["ci_level"], seed=cfg["seed"] + 1),
        "subset_stability": subset_stability(samples, seed=cfg["seed"] + 2),
    })


def run_experiment(db: Session, dataset: Dataset, name: str | None, config: dict | None) -> Experiment:
    cfg = normalise_config(config)
    exp = Experiment(dataset_id=dataset.id, name=(name or f"{dataset.name} evaluation")[:200], status="running", config=cfg)
    db.add(exp)
    db.commit()
    try:
        df = load_dataset_frame(dataset)
        if cfg["tasks"]:
            df = df[df["task"].isin(cfg["tasks"])].reset_index(drop=True)
            if df.empty:
                raise ValueError("None of the selected tasks are in this dataset.")
        samples = score_dataframe(df, case_sensitive=cfg["case_sensitive"])
        exp.summary = jsonable(summarise(samples))
        exp.statistics = compute_statistics(samples, cfg)
        db.execute(delete(SampleResult).where(SampleResult.experiment_id == exp.id))
        db.bulk_insert_mappings(SampleResult, [
            {**{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()}, "experiment_id": exp.id}
            for rec in samples.to_dict("records")
        ])
        exp.status = "completed"
        exp.completed_at = datetime.now(timezone.utc)
    except Exception as exc:  # recorded on the experiment and surfaced in the UI
        db.rollback()
        exp = db.get(Experiment, exp.id)
        exp.status = "failed"
        exp.error = str(exc)[:2000]
    db.commit()
    db.refresh(exp)
    return exp


def load_samples(db: Session, experiment_id: int) -> pd.DataFrame:
    rows = db.execute(select(SampleResult).where(SampleResult.experiment_id == experiment_id)
                      .order_by(SampleResult.row_index)).scalars().all()
    return pd.DataFrame([{c: getattr(r, c) for c in SAMPLE_COLUMNS} for r in rows], columns=SAMPLE_COLUMNS)


def subset_analysis(samples: pd.DataFrame, *, tasks: list[str] | None, models: list[str] | None,
                    per_model_n: int | None, seed: int, n_resamples: int, ci_level: float) -> dict:
    """Re-run the summary, CIs and trend check on a user-chosen subset of the test items."""
    sub = samples
    if tasks:
        sub = sub[sub["task"].isin(tasks)]
    if models:
        sub = sub[sub["model_name"].isin(models)]
    if sub.empty:
        raise ValueError("The selected subset is empty.")
    if per_model_n:
        rng = np.random.default_rng(seed)
        # Sample the same test items for every model where possible, so models stay comparable.
        keys = sub[["task", "input", "expected_output"]].drop_duplicates()
        if per_model_n < len(keys):
            chosen = keys.iloc[rng.choice(len(keys), size=per_model_n, replace=False)]
            sub = sub.merge(chosen, on=["task", "input", "expected_output"])
    return jsonable({
        "n_samples": int(len(sub)),
        "per_model_n": sub.groupby("model_name").size().to_dict(),
        "summary": summarise(sub),
        "confidence_intervals": confidence_intervals(sub, n_resamples, ci_level, seed, by_task=False),
        "trends": analyze_trends(sub),
        "sample_size": sample_size_analysis(sub),
    })
