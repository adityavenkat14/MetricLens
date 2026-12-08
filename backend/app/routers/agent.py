"""AI analysis and chat endpoints for one experiment."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..agent.agent import chat, generate_analysis
from ..agent.llm import resolve_provider
from ..agent.tools import TOOL_SPECS
from ..db import get_db
from ..models import Analysis, ChatMessage
from ..schemas import ChatRequest
from .experiments import get_experiment_or_404

router = APIRouter(prefix="/api", tags=["agent"])


def _meta(trace: list) -> dict:
    return next((t for t in trace if t.get("tool") == "_meta"), {})


def serialize_analysis(a: Analysis) -> dict:
    meta = _meta(a.tool_trace)
    return {"id": a.id, "experiment_id": a.experiment_id, "provider": a.provider, "model": a.model, "content": a.content,
            "tool_trace": [t for t in a.tool_trace if t.get("tool") != "_meta"], "citations": meta.get("citations", []),
            "grounding": meta.get("grounding"), "created_at": a.created_at.isoformat()}


def serialize_message(m: ChatMessage) -> dict:
    meta = _meta(m.tool_trace or [])
    return {"id": m.id, "role": m.role, "content": m.content, "provider": m.provider,
            "tool_trace": [t for t in (m.tool_trace or []) if t.get("tool") != "_meta"],
            "citations": m.citations or [], "grounding": meta.get("grounding"), "elapsed_ms": meta.get("elapsed_ms"),
            "created_at": m.created_at.isoformat()}


@router.get("/agent/info")
def agent_info():
    return {**resolve_provider().public(), "tools": [{"name": t["name"], "description": t["description"]} for t in TOOL_SPECS]}


@router.post("/experiments/{experiment_id}/analysis")
def create_analysis(experiment_id: int, db: Session = Depends(get_db)):
    exp = get_experiment_or_404(db, experiment_id)
    try:
        return serialize_analysis(generate_analysis(db, exp))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/experiments/{experiment_id}/analyses")
def list_analyses(experiment_id: int, db: Session = Depends(get_db)):
    get_experiment_or_404(db, experiment_id)
    rows = db.execute(select(Analysis).where(Analysis.experiment_id == experiment_id)
                      .order_by(Analysis.created_at.desc())).scalars().all()
    return [serialize_analysis(a) for a in rows]


@router.post("/experiments/{experiment_id}/chat")
def post_chat(experiment_id: int, body: ChatRequest, db: Session = Depends(get_db)):
    exp = get_experiment_or_404(db, experiment_id)
    try:
        return serialize_message(chat(db, exp, body.message))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/experiments/{experiment_id}/chat")
def get_chat(experiment_id: int, db: Session = Depends(get_db)):
    get_experiment_or_404(db, experiment_id)
    rows = db.execute(select(ChatMessage).where(ChatMessage.experiment_id == experiment_id)
                      .order_by(ChatMessage.created_at, ChatMessage.id)).scalars().all()
    return [serialize_message(m) for m in rows]


@router.delete("/experiments/{experiment_id}/chat")
def clear_chat(experiment_id: int, db: Session = Depends(get_db)):
    get_experiment_or_404(db, experiment_id)
    db.execute(delete(ChatMessage).where(ChatMessage.experiment_id == experiment_id))
    db.commit()
    return {"cleared": experiment_id}
