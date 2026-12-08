"""Dataset upload, demo loading, listing and preview."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Dataset
from ..services.ingest import DatasetValidationError, ParsedDataset, validate_csv

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

PREVIEW_COLUMNS = ["model_name", "model_size", "task", "input", "expected_output", "generated_output"]


def serialize_dataset(d: Dataset, preview: list[dict] | None = None) -> dict:
    out = {
        "id": d.id, "name": d.name, "filename": d.filename, "source": d.source, "n_rows": d.n_rows,
        "n_models": d.n_models, "n_tasks": d.n_tasks, "has_model_size": d.has_model_size,
        "has_probability": d.has_probability, "columns": d.columns, "warnings": d.warnings,
        "created_at": d.created_at.isoformat() if d.created_at else None,
        "experiment_count": len(d.experiments),
    }
    if preview is not None:
        out["preview"] = preview
    return out


def _preview(parsed: ParsedDataset, n: int = 8) -> list[dict]:
    cols = [c for c in PREVIEW_COLUMNS if c in parsed.df.columns]
    rows = parsed.df[cols].head(n).to_dict("records")
    return [{k: (v[:300] if isinstance(v, str) else v) for k, v in r.items()} for r in rows]


def _store(db: Session, raw: bytes, filename: str, parsed: ParsedDataset, source: str, name: str) -> Dataset:
    s = get_settings()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)[:100] or "dataset.csv"
    path = s.upload_dir / f"{uuid.uuid4().hex}_{safe}"
    path.write_bytes(raw)
    d = Dataset(
        name=name[:200], filename=safe, source=source, stored_path=str(path), n_rows=len(parsed.df),
        n_models=parsed.n_models, n_tasks=parsed.n_tasks, has_model_size=parsed.has_model_size,
        has_probability=parsed.has_probability, columns=parsed.original_columns, warnings=parsed.warnings,
    )
    db.add(d)
    db.commit()
    db.refresh(d)
    return d


def _validate(raw: bytes, filename: str) -> ParsedDataset:
    s = get_settings()
    try:
        return validate_csv(raw, filename, max_bytes=int(s.max_upload_mb * 1e6), max_rows=s.max_rows,
                            max_field_chars=s.max_field_chars)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=422, detail={"message": "The dataset did not pass validation.", "errors": exc.errors})


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    s = get_settings()
    limit = int(s.max_upload_mb * 1e6)
    raw = await file.read(limit + 1)  # read at most one byte past the limit
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail={"message": f"File exceeds the {s.max_upload_mb:.0f} MB limit.", "errors": []})
    filename = file.filename or "upload.csv"
    parsed = _validate(raw, filename)
    d = _store(db, raw, filename, parsed, "upload", Path(filename).stem)
    return serialize_dataset(d, _preview(parsed))


@router.post("/demo")
def load_demo(db: Session = Depends(get_db)):
    path = get_settings().sample_dir / "demo_dataset.csv"
    if not path.exists():
        raise HTTPException(status_code=500, detail="Demo dataset missing; run scripts/generate_demo_data.py")
    raw = path.read_bytes()
    parsed = _validate(raw, path.name)  # same validation as any upload
    d = _store(db, raw, path.name, parsed, "demo", "Demo: simulated model family")
    return serialize_dataset(d, _preview(parsed))


@router.get("/sample-template")
def sample_template():
    path = get_settings().sample_dir / "sample_template.csv"
    return FileResponse(path, media_type="text/csv", filename="metriclens_sample.csv")


@router.get("/demo/download")
def demo_download():
    path = get_settings().sample_dir / "demo_dataset.csv"
    return FileResponse(path, media_type="text/csv", filename="metriclens_demo_dataset.csv")


@router.get("")
def list_datasets(db: Session = Depends(get_db)):
    rows = db.execute(select(Dataset).order_by(Dataset.created_at.desc())).scalars().all()
    return [serialize_dataset(d) for d in rows]


@router.get("/{dataset_id}")
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    raw = Path(d.stored_path).read_bytes()
    parsed = validate_csv(raw, d.filename, max_bytes=len(raw) + 1, max_rows=10**7, max_field_chars=get_settings().max_field_chars)
    out = serialize_dataset(d, _preview(parsed))
    out["tasks"] = sorted(parsed.df["task"].unique().tolist())
    out["models"] = parsed.df["model_name"].drop_duplicates().tolist()
    return out


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(status_code=404, detail="Dataset not found")
    path = Path(d.stored_path)
    db.delete(d)
    db.commit()
    if path.exists() and path.parent == get_settings().upload_dir:
        path.unlink()
    return {"deleted": dataset_id}
