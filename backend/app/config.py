"""Application settings, loaded from environment variables (and an optional backend/.env file).

API keys are only ever read here, on the server. They are never returned by any endpoint.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        # Empty values (as in .env.example) mean "use the default", so they are not exported.
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv(BACKEND_DIR / ".env")


class Settings:
    def __init__(self) -> None:
        self.database_url: str = os.getenv("DATABASE_URL") or f"sqlite:///{(DATA_DIR / 'metriclens.db').as_posix()}"
        self.upload_dir: Path = Path(os.getenv("UPLOAD_DIR") or DATA_DIR / "uploads")
        self.sample_dir: Path = DATA_DIR / "sample"
        self.papers_dir: Path = DATA_DIR / "papers"
        self.chroma_dir: Path = Path(os.getenv("CHROMA_DIR") or DATA_DIR / "chroma")
        self.reports_dir: Path = Path(os.getenv("REPORTS_DIR") or DATA_DIR / "reports")

        # Upload guardrails
        self.max_upload_mb: float = float(os.getenv("MAX_UPLOAD_MB", "10"))
        self.max_rows: int = int(os.getenv("MAX_ROWS", "50000"))
        self.max_field_chars: int = int(os.getenv("MAX_FIELD_CHARS", "5000"))

        # LLM
        self.llm_provider: str = os.getenv("LLM_PROVIDER", "").strip().lower()  # anthropic | groq | offline | ""
        self.llm_model: str = os.getenv("LLM_MODEL", "").strip()
        self.llm_effort: str = os.getenv("LLM_EFFORT", "medium").strip() or "medium"
        self.anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.agent_max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "6"))

        # RAG
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

        # CORS
        self.cors_origins: list[str] = [
            o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
        ]

        for d in (self.upload_dir, self.sample_dir, self.papers_dir, self.chroma_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
