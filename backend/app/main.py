"""MetricLens API."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .agent.llm import resolve_provider
from .config import get_settings
from .db import init_db
from .rag import pipeline
from .routers import agent, datasets, experiments, knowledge, reports

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("metriclens")

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if settings.seed_real_experiments:
        from .seed import seed_real_experiments

        try:
            seed_real_experiments()
        except Exception:
            log.exception("Loading the real-model experiments failed; the app starts without them")
    if os.getenv("SKIP_RAG_BUILD") != "1":
        pipeline.build_in_background()
    log.info("LLM provider: %s", resolve_provider().public())
    yield


app = FastAPI(title="MetricLens API", version="1.0.0", lifespan=lifespan,
              description="AI model evaluation and metric analysis platform.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": {"message": "Invalid request.", "errors": errors}})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/", include_in_schema=False)
def root():
    return {"name": "MetricLens API", "docs": "/docs", "health": "/api/health", "ui": "http://localhost:5173"}


@app.get("/api/health")
def health():
    kb = pipeline.status()
    return {"status": "ok", "llm": resolve_provider().public(),
            "knowledge_base": {"status": kb["status"], "n_chunks": kb["n_chunks"], "embedder": kb["embedder"]},
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_rows": settings.max_rows}}


for r in (datasets.router, experiments.router, agent.router, knowledge.router, reports.router):
    app.include_router(r)
