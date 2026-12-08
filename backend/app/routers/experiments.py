"""Evaluation runs, results, per-sample inspection, subset analysis, CSV export and the dashboard."""
from __future__ import annotations

import csv
import io

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Analysis, Dataset, Experiment, Report, SampleResult
from ..schemas import ExperimentCreate, SubsetRequest
from ..services.evaluation import SAMPLE_COLUMNS
from ..services.experiments import load_samples, run_experiment, subset_analysis
from ..services.metrics import METRICS

router = APIRouter(prefix="/api", tags=["experiments"])


def serialize_experiment(e: Experiment, full: bool = False) -> dict:
    out = {
        "id": e.id, "name": e.name, "status": e.status, "dataset_id": e.dataset_id,
        "dataset_name": e.dataset.name if e.dataset else None, "config": e.config, "error": e.error,
        "created_at": e.created_at.isoformat() if e.created_at else None,
        "completed_at": e.completed_at.isoformat() if e.completed_at else None,
        "n_samples": (e.summary or {}).get("n_samples"), "n_models": (e.summary or {}).get("n_models"),
        "n_tasks": (e.summary or {}).get("n_tasks"),
        "warning_count": len(((e.statistics or {}).get("trends") or {}).get("emergence_warnings", [])),
        "sample_size_status": ((e.statistics or {}).get("sample_size") or {}).get("overall_status"),
    }
    if full:
        out["summary"] = e.summary
        out["statistics"] = e.statistics
    return out


def get_experiment_or_404(db: Session, experiment_id: int) -> Experiment:
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return e


@router.get("/metrics/definitions")
def metric_definitions():
    return METRICS


@router.post("/experiments")
def create_experiment(body: ExperimentCreate, db: Session = Depends(get_db)):
    d = db.get(Dataset, body.dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    e = run_experiment(db, d, body.name, body.config.model_dump())
    if e.status == "failed":
        raise HTTPException(status_code=422, detail={"message": "Evaluation failed.", "errors": [e.error], "experiment_id": e.id})
    return serialize_experiment(e, full=True)


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)):
    rows = db.execute(select(Experiment).order_by(Experiment.created_at.desc())).scalars().all()
    return [serialize_experiment(e) for e in rows]


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    return serialize_experiment(get_experiment_or_404(db, experiment_id), full=True)


@router.delete("/experiments/{experiment_id}")
def delete_experiment(experiment_id: int, db: Session = Depends(get_db)):
    e = get_experiment_or_404(db, experiment_id)
    db.delete(e)
    db.commit()
    return {"deleted": experiment_id}


@router.get("/experiments/{experiment_id}/samples")
def list_samples(experiment_id: int, model: str | None = None, task: str | None = None,
                 only_incorrect: bool = False, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                 db: Session = Depends(get_db)):
    get_experiment_or_404(db, experiment_id)
    q = select(SampleResult).where(SampleResult.experiment_id == experiment_id)
    if model:
        q = q.where(SampleResult.model_name == model)
    if task:
        q = q.where(SampleResult.task == task)
    if only_incorrect:
        q = q.where(SampleResult.exact_match < 1)
    total = db.execute(select(func.count()).select_from(q.subquery())).scalar_one()
    rows = db.execute(q.order_by(SampleResult.row_index).limit(limit).offset(offset)).scalars().all()
    return {"total": total, "items": [{c: getattr(r, c) for c in SAMPLE_COLUMNS} for r in rows]}


@router.post("/experiments/{experiment_id}/subset")
def run_subset(experiment_id: int, body: SubsetRequest, db: Session = Depends(get_db)):
    e = get_experiment_or_404(db, experiment_id)
    if e.status != "completed":
        raise HTTPException(status_code=409, detail="Experiment has not completed.")
    try:
        return subset_analysis(load_samples(db, experiment_id), tasks=body.tasks, models=body.models,
                               per_model_n=body.per_model_n, seed=body.seed, n_resamples=body.n_resamples,
                               ci_level=body.ci_level)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


def _csv_safe(value):
    """Neutralise spreadsheet formula injection in exported cells."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


@router.get("/experiments/{experiment_id}/export.csv")
def export_samples(experiment_id: int, db: Session = Depends(get_db)):
    get_experiment_or_404(db, experiment_id)
    samples = load_samples(db, experiment_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SAMPLE_COLUMNS)
    for rec in samples.itertuples(index=False):
        w.writerow([_csv_safe(v) for v in rec])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="experiment_{experiment_id}_samples.csv"'})


@router.get("/dashboard")
def dashboard(experiment_id: int | None = None, metric: str = "exact_match", db: Session = Depends(get_db)):
    if metric not in METRICS:
        raise HTTPException(status_code=422, detail="Unknown metric")
    recent = db.execute(select(Experiment).order_by(Experiment.created_at.desc()).limit(8)).scalars().all()
    if experiment_id:
        current = get_experiment_or_404(db, experiment_id)
    else:
        current = db.execute(select(Experiment).where(Experiment.status == "completed")
                             .order_by(Experiment.created_at.desc()).limit(1)).scalar_one_or_none()
    totals = {
        "datasets": db.execute(select(func.count(Dataset.id))).scalar_one(),
        "experiments": db.execute(select(func.count(Experiment.id))).scalar_one(),
        "analyses": db.execute(select(func.count(Analysis.id))).scalar_one(),
        "reports": db.execute(select(func.count(Report.id))).scalar_one(),
    }
    out = {"totals": totals, "recent_experiments": [serialize_experiment(e) for e in recent], "current": None}
    if current and current.status == "completed":
        summ, stats = current.summary, current.statistics
        best = summ["best_by_metric"].get(metric)
        warnings = stats["trends"]["emergence_warnings"]
        size_status = stats["sample_size"]["overall_status"]
        status = "attention" if warnings or size_status != "adequate" else "ok"
        out["current"] = {
            "experiment": serialize_experiment(current),
            "metric": metric,
            "best_model": best,
            "models": [{"model": r["model"], "model_size": r["model_size"], "n": r["n"], "value": r["metrics"].get(metric)}
                       for r in summ["models"]],
            "metrics_available": summ["metrics_available"],
            "status": {
                "level": status,
                "emergence_warnings": len(warnings),
                "sample_size": size_status,
                "metrics_disagree_on_winner": stats["sensitivity"]["metrics_disagree_on_winner"],
            },
        }
    return out
