"""Central configuration for SteamSieve."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("STEAMSIEVE_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = Path(os.environ.get("STEAMSIEVE_DB_PATH", DATA_DIR / "steamsieve.db"))
MEDIA_CACHE_DIR = DATA_DIR / "media"
MODELS_DIR = DATA_DIR / "models"

# Polite Steam API rate limiting (seconds between requests)
STEAM_STORE_DELAY_SEC = 1.3
STEAM_REVIEW_DELAY_SEC = 0.8
STEAM_IMAGE_DELAY_SEC = 0.2
HTTP_TIMEOUT_SEC = 20.0

DEFAULT_TEXT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_IMAGE_MODEL = "clip-ViT-B-32"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def ensure_data_dirs(db_path: Path | None = None) -> Path:
    """Create data, media cache, and model directories if needed."""
    target_db = db_path or DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    MEDIA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return target_db
