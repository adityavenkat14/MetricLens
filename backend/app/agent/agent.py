"""The single tool-using analysis agent: one entry point for both the written analysis and the chat."""
from __future__ import annotations

import logging
import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Analysis, ChatMessage, Experiment
from .guardrails import ANALYSIS_REQUEST, check_numbers_grounded, clean_user_message
from .llm import LLMError, ProviderInfo, resolve_provider, run_llm
from .tools import Toolbox

log = logging.getLogger("metriclens.agent")
HISTORY_TURNS = 8


def _trace(tb: Toolbox) -> list[dict]:
    out = []
    for c in tb.calls:
        preview = str(c.output)
        out.append({"tool": c.name, "input": c.input, "duration_ms": c.duration_ms, "error": c.error,
                    "output_preview": preview[:600] + ("…" if len(preview) > 600 else "")})
    return out


def _run(db: Session, exp: Experiment, message: str, mode: str, history: list[dict]) -> dict:
    if exp.status != "completed":
        raise ValueError("Run the evaluation before asking the analyst.")
    info = resolve_provider()
    tb = Toolbox(db=db, experiment=exp)
    start = time.perf_counter()
    try:
        answer = run_llm(info, tb, history, message, mode)
    except LLMError as exc:
        # Fall back to the offline analyst so the user still gets a grounded answer, and say why.
        log.warning("LLM call failed, using offline analyst: %s", exc)
        from .offline import run_offline

        tb.calls.clear()
        answer = f"> The {info.name} model could not be used ({exc}). Showing the offline analysis instead.\n\n" \
                 + run_offline(tb, message, mode)
        info = ProviderInfo("offline", "rule-based analyst", note=str(exc))
    grounding = check_numbers_grounded(answer, [c.output for c in tb.calls])
    return {"answer": answer, "tool_trace": _trace(tb), "citations": tb.citations, "provider": info.public(),
            "grounding": grounding, "elapsed_ms": int((time.perf_counter() - start) * 1000)}


def generate_analysis(db: Session, exp: Experiment) -> Analysis:
    result = _run(db, exp, ANALYSIS_REQUEST, "analysis", [])
    a = Analysis(experiment_id=exp.id, provider=result["provider"]["provider"], model=result["provider"]["model"],
                 content=result["answer"], tool_trace=result["tool_trace"] + [{"tool": "_meta", "citations": result["citations"],
                                                                                "grounding": result["grounding"]}])
    db.add(a)
    db.commit()
    db.refresh(a)
    return a


def chat(db: Session, exp: Experiment, message: str) -> ChatMessage:
    message = clean_user_message(message)
    if not message:
        raise ValueError("Message is empty.")
    prior = db.execute(select(ChatMessage).where(ChatMessage.experiment_id == exp.id)
                       .order_by(ChatMessage.created_at.desc()).limit(HISTORY_TURNS * 2)).scalars().all()
    history = [{"role": m.role, "content": m.content} for m in reversed(prior)]
    db.add(ChatMessage(experiment_id=exp.id, role="user", content=message))
    db.commit()
    result = _run(db, exp, message, "chat", history)
    reply = ChatMessage(experiment_id=exp.id, role="assistant", content=result["answer"], tool_trace=result["tool_trace"],
                        citations=result["citations"], provider=result["provider"]["provider"])
    reply.tool_trace = result["tool_trace"] + [{"tool": "_meta", "grounding": result["grounding"],
                                                "provider": result["provider"], "elapsed_ms": result["elapsed_ms"]}]
    db.add(reply)
    db.commit()
    db.refresh(reply)
    return reply
