"""Request bodies. Responses are plain dicts built by the routers' serialisers."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ExperimentConfig(BaseModel):
    case_sensitive: bool = False
    n_resamples: int = Field(2000, ge=200, le=10000)
    ci_level: float = Field(0.95, ge=0.8, le=0.99)
    seed: int = 42
    tasks: list[str] | None = None


class ExperimentCreate(BaseModel):
    dataset_id: int
    name: str | None = Field(None, max_length=200)
    config: ExperimentConfig = ExperimentConfig()


class SubsetRequest(BaseModel):
    tasks: list[str] | None = None
    models: list[str] | None = None
    per_model_n: int | None = Field(None, ge=5, le=50000)
    seed: int = 0
    n_resamples: int = Field(1000, ge=200, le=5000)
    ci_level: float = Field(0.95, ge=0.8, le=0.99)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class KnowledgeQuery(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    k: int = Field(5, ge=1, le=10)


class ReportRequest(BaseModel):
    include_ai_interpretation: bool = True
