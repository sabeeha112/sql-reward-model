"""Paths and constants shared across the project."""
from __future__ import annotations

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_DIR = DATA_DIR / "db"
DATASET_PATH = DATA_DIR / "dataset.jsonl"
DATASET_STATS_PATH = DATA_DIR / "dataset_stats.json"
LLM_CACHE_DIR = DATA_DIR / "llm_cache"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# The database is frozen in time so that "last month" always means the same dates.
TODAY = date(2025, 6, 15)
ORDERS_START = date(2024, 1, 1)
SIGNUPS_START = date(2023, 1, 1)

# Three copies of the database with different random data. A query only counts as
# correct if it matches the reference answer on all three ("test-suite accuracy").
DB_SEEDS = (0, 1, 2)
PRIMARY_DB_SEED = 0

EXEC_TIMEOUT_S = 2.0
MAX_ROWS = 5000

# Each example keeps at most this many broken variants.
MAX_BAD_PER_EXAMPLE = 6
# SELECT * and CROSS JOIN are trivial to spot, so cap them to keep the task from being too easy.
MAX_PER_CATEGORY = {"unsafe": 1}


def db_path(seed: int) -> Path:
    return DB_DIR / f"shop_seed{seed}.sqlite"
