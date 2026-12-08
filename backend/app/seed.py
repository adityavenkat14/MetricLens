"""Load the three real-model experiments into an empty database (used by hosted deployments).

Hosted platforms such as Vercel start each instance with an empty, temporary database. With
SEED_REAL_EXPERIMENTS on (the default on Vercel), startup takes the real model outputs shipped in
data/external/ through exactly the path a user takes: CSV validation and storage as on upload,
then a normal evaluation run with the default settings. Nothing is pre-computed or hard-coded.
"""
from __future__ import annotations

import logging

from sqlalchemy import func, select

from .config import get_settings
from .db import SessionLocal
from .models import Dataset
from .routers.datasets import _store, _validate
from .schemas import ExperimentConfig
from .services.experiments import run_experiment

log = logging.getLogger("metriclens.seed")

REAL_EXPERIMENTS = [
    ("gsm8k_qwen15_leaderboard.csv", "GSM8K - Qwen1.5 family (Open LLM Leaderboard outputs)"),
    ("gsm8k_pythia_leaderboard.csv", "GSM8K - Pythia family (Open LLM Leaderboard outputs)"),
    ("bigbench_arithmetic_addition_3shot_bigg.csv", "BIG-bench arithmetic (addition, 3-shot) - BIG-G family"),
]


def seed_real_experiments() -> int:
    """Evaluate the bundled real-model datasets if the database has no datasets yet. Returns how many ran."""
    s = get_settings()
    db = SessionLocal()
    try:
        if db.scalar(select(func.count()).select_from(Dataset)):
            return 0
        done = 0
        for filename, experiment_name in REAL_EXPERIMENTS:
            path = s.external_dir / filename
            if not path.exists():
                log.warning("Seed file missing: %s", path)
                continue
            raw = path.read_bytes()
            parsed = _validate(raw, filename)
            dataset = _store(db, raw, filename, parsed, "upload", path.stem)
            exp = run_experiment(db, dataset, experiment_name, ExperimentConfig().model_dump())
            log.info("Seeded experiment #%s (%s): %s", exp.id, exp.status, experiment_name)
            done += 1
        return done
    finally:
        db.close()
