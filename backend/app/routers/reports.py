"""PDF report generation and download."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Report
from ..schemas import ReportRequest
from ..services.report import create_report
from .experiments import get_experiment_or_404

router = APIRouter(prefix="/api", tags=["reports"])


def serialize_report(r: Report) -> dict:
    return {"id": r.id, "experiment_id": r.experiment_id, "experiment_name": r.experiment.name if r.experiment else None,
            "filename": r.filename, "size_bytes": r.size_bytes, "includes_ai_interpretation": r.includes_ai_interpretation,
            "download_url": f"/api/reports/{r.id}/download", "created_at": r.created_at.isoformat()}


@router.post("/experiments/{experiment_id}/reports")
def generate_report(experiment_id: int, body: ReportRequest, db: Session = Depends(get_db)):
    exp = get_experiment_or_404(db, experiment_id)
    try:
        return serialize_report(create_report(db, exp, include_ai_interpretation=body.include_ai_interpretation))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/reports")
def list_reports(db: Session = Depends(get_db)):
    rows = db.execute(select(Report).order_by(Report.created_at.desc())).scalars().all()
    return [serialize_report(r) for r in rows]


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db)):
    r = db.get(Report, report_id)
    if not r:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(r.stored_path).resolve()
    if path.parent != get_settings().reports_dir.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing")
    return FileResponse(path, media_type="application/pdf", filename=r.filename)


@router.delete("/reports/{report_id}")
def delete_report(report_id: int, db: Session = Depends(get_db)):
    r = db.get(Report, report_id)
    if not r:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(r.stored_path)
    db.delete(r)
    db.commit()
    if path.exists() and path.resolve().parent == get_settings().reports_dir.resolve():
        path.unlink()
    return {"deleted": report_id}
