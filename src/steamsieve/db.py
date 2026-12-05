"""SQLite database schema and helper functions for SteamSieve."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from steamsieve.config import DB_PATH, ensure_data_dirs

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS items (
    item_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    creator_name TEXT,
    publisher_name TEXT,
    release_date TEXT,
    release_ts INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(platform, external_id)
);

CREATE INDEX IF NOT EXISTS idx_items_platform ON items(platform);
CREATE INDEX IF NOT EXISTS idx_items_publisher ON items(publisher_name);
CREATE INDEX IF NOT EXISTS idx_items_creator ON items(creator_name);
CREATE INDEX IF NOT EXISTS idx_items_release_ts ON items(release_ts);

CREATE TABLE IF NOT EXISTS steam_games (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    appid INTEGER NOT NULL UNIQUE,
    app_type TEXT,
    is_free INTEGER DEFAULT 0,
    price_cents INTEGER,
    discount_percent INTEGER DEFAULT 0,
    coming_soon INTEGER DEFAULT 0,
    early_access INTEGER DEFAULT 0,
    short_description TEXT,
    about_the_game TEXT,
    developers_json TEXT,
    publishers_json TEXT,
    genres_json TEXT,
    categories_json TEXT,
    tags_json TEXT,
    supported_languages TEXT,
    language_count INTEGER DEFAULT 0,
    has_demo INTEGER DEFAULT 0,
    demo_count INTEGER DEFAULT 0,
    dlc_count INTEGER DEFAULT 0,
    achievement_count INTEGER DEFAULT 0,
    movie_count INTEGER DEFAULT 0,
    screenshot_count INTEGER DEFAULT 0,
    screenshots_json TEXT,
    header_image TEXT,
    capsule_image TEXT,
    website TEXT,
    support_url TEXT,
    metacritic_score INTEGER,
    recommendations_total INTEGER DEFAULT 0,
    ai_disclosed INTEGER DEFAULT 0,
    ai_disclosure_text TEXT,
    raw_appdetails_json TEXT
);

CREATE TABLE IF NOT EXISTS steam_reviews_summary (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    total_reviews INTEGER DEFAULT 0,
    total_positive INTEGER DEFAULT 0,
    total_negative INTEGER DEFAULT 0,
    positive_ratio REAL,
    review_score_desc TEXT,
    sampled_count INTEGER DEFAULT 0,
    pos_median_playtime_hrs REAL,
    neg_median_playtime_hrs REAL,
    pos_p90_playtime_hrs REAL,
    low_game_count_pos_ratio REAL,
    free_key_pos_ratio REAL,
    review_burstiness_48h REAL,
    slop_keyword_neg_ratio REAL,
    median_review_len REAL,
    raw_sample_json TEXT,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS curators (
    curator_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    name TEXT NOT NULL,
    trust_weight REAL NOT NULL DEFAULT 1.0,
    notes TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS curator_recommendations (
    curator_id TEXT NOT NULL REFERENCES curators(curator_id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    recommendation_type TEXT NOT NULL DEFAULT 'recommended',
    blurb TEXT,
    recommended_at TEXT,
    PRIMARY KEY (curator_id, item_id)
);

CREATE INDEX IF NOT EXISTS idx_curator_recs_item ON curator_recommendations(item_id);

CREATE TABLE IF NOT EXISTS embeddings (
    item_id TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (item_id, kind)
);

CREATE TABLE IF NOT EXISTS item_features (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    features_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pairwise_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_a TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    item_b TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    winner TEXT NOT NULL CHECK (winner IN ('a', 'b', 'tie')),
    rater TEXT NOT NULL DEFAULT 'local',
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pairwise_a ON pairwise_labels(item_a);
CREATE INDEX IF NOT EXISTS idx_pairwise_b ON pairwise_labels(item_b);

CREATE TABLE IF NOT EXISTS anchor_labels (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    effort_tier TEXT NOT NULL CHECK (effort_tier IN ('high', 'medium', 'low', 'slop')),
    numeric_score REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    effort_score REAL NOT NULL,
    cold_start_score REAL,
    confidence REAL NOT NULL,
    model_version TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    scored_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = ensure_data_dirs(db_path)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> Path:
    target = ensure_data_dirs(db_path)
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
    return target


def pack_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return arr.tobytes()


def unpack_vector(blob: bytes, dim: int | None = None) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    if dim is not None and arr.size != dim:
        raise ValueError(f"Expected vector dim {dim}, got {arr.size}")
    return arr


def save_embedding(
    conn: sqlite3.Connection,
    item_id: str,
    kind: str,
    model_name: str,
    vec: np.ndarray,
) -> None:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    conn.execute(
        """
        INSERT INTO embeddings (item_id, kind, model_name, dim, vec, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id, kind) DO UPDATE SET
            model_name = excluded.model_name,
            dim = excluded.dim,
            vec = excluded.vec,
            updated_at = excluded.updated_at
        """,
        (item_id, kind, model_name, int(arr.size), pack_vector(arr), utc_now_iso()),
    )


def load_embeddings(conn: sqlite3.Connection, kind: str) -> dict[str, np.ndarray]:
    rows = conn.execute(
        "SELECT item_id, dim, vec FROM embeddings WHERE kind = ?", (kind,)
    ).fetchall()
    return {row["item_id"]: unpack_vector(row["vec"], row["dim"]) for row in rows}


def upsert_steam_game(conn: sqlite3.Connection, game: dict[str, Any]) -> str:
    """Insert or update a Steam game across `items` and `steam_games`."""
    appid = int(game["appid"])
    item_id = f"steam:{appid}"
    now = utc_now_iso()

    developers = game.get("developers") or []
    publishers = game.get("publishers") or []
    creator_name = developers[0] if developers else None
    publisher_name = publishers[0] if publishers else creator_name

    conn.execute(
        """
        INSERT INTO items (
            item_id, platform, external_id, title, creator_name, publisher_name,
            release_date, release_ts, created_at, updated_at
        )
        VALUES (?, 'steam', ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            title = excluded.title,
            creator_name = excluded.creator_name,
            publisher_name = excluded.publisher_name,
            release_date = excluded.release_date,
            release_ts = excluded.release_ts,
            updated_at = excluded.updated_at
        """,
        (
            item_id,
            str(appid),
            game.get("title") or f"App {appid}",
            creator_name,
            publisher_name,
            game.get("release_date"),
            game.get("release_ts"),
            now,
            now,
        ),
    )

    conn.execute(
        """
        INSERT INTO steam_games (
            item_id, appid, app_type, is_free, price_cents, discount_percent,
            coming_soon, early_access, short_description, about_the_game,
            developers_json, publishers_json, genres_json, categories_json, tags_json,
            supported_languages, language_count, has_demo, demo_count, dlc_count,
            achievement_count, movie_count, screenshot_count, screenshots_json,
            header_image, capsule_image, website, support_url, metacritic_score,
            recommendations_total, ai_disclosed, ai_disclosure_text, raw_appdetails_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            app_type = excluded.app_type,
            is_free = excluded.is_free,
            price_cents = excluded.price_cents,
            discount_percent = excluded.discount_percent,
            coming_soon = excluded.coming_soon,
            early_access = excluded.early_access,
            short_description = excluded.short_description,
            about_the_game = excluded.about_the_game,
            developers_json = excluded.developers_json,
            publishers_json = excluded.publishers_json,
            genres_json = excluded.genres_json,
            categories_json = excluded.categories_json,
            tags_json = excluded.tags_json,
            supported_languages = excluded.supported_languages,
            language_count = excluded.language_count,
            has_demo = excluded.has_demo,
            demo_count = excluded.demo_count,
            dlc_count = excluded.dlc_count,
            achievement_count = excluded.achievement_count,
            movie_count = excluded.movie_count,
            screenshot_count = excluded.screenshot_count,
            screenshots_json = excluded.screenshots_json,
            header_image = excluded.header_image,
            capsule_image = excluded.capsule_image,
            website = excluded.website,
            support_url = excluded.support_url,
            metacritic_score = excluded.metacritic_score,
            recommendations_total = excluded.recommendations_total,
            ai_disclosed = excluded.ai_disclosed,
            ai_disclosure_text = excluded.ai_disclosure_text,
            raw_appdetails_json = excluded.raw_appdetails_json
        """,
        (
            item_id,
            appid,
            game.get("app_type"),
            int(bool(game.get("is_free"))),
            game.get("price_cents"),
            int(game.get("discount_percent") or 0),
            int(bool(game.get("coming_soon"))),
            int(bool(game.get("early_access"))),
            game.get("short_description"),
            game.get("about_the_game"),
            json.dumps(developers),
            json.dumps(publishers),
            json.dumps(game.get("genres") or []),
            json.dumps(game.get("categories") or []),
            json.dumps(game.get("tags") or []),
            game.get("supported_languages"),
            int(game.get("language_count") or 0),
            int(bool(game.get("has_demo"))),
            int(game.get("demo_count") or 0),
            int(game.get("dlc_count") or 0),
            int(game.get("achievement_count") or 0),
            int(game.get("movie_count") or 0),
            int(game.get("screenshot_count") or 0),
            json.dumps(game.get("screenshots") or []),
            game.get("header_image"),
            game.get("capsule_image"),
            game.get("website"),
            game.get("support_url"),
            game.get("metacritic_score"),
            int(game.get("recommendations_total") or 0),
            int(bool(game.get("ai_disclosed"))),
            game.get("ai_disclosure_text"),
            json.dumps(game.get("raw_appdetails")) if game.get("raw_appdetails") is not None else None,
        ),
    )
    return item_id


def upsert_review_summary(conn: sqlite3.Connection, item_id: str, summary: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO steam_reviews_summary (
            item_id, total_reviews, total_positive, total_negative, positive_ratio,
            review_score_desc, sampled_count, pos_median_playtime_hrs,
            neg_median_playtime_hrs, pos_p90_playtime_hrs, low_game_count_pos_ratio,
            free_key_pos_ratio, review_burstiness_48h, slop_keyword_neg_ratio,
            median_review_len, raw_sample_json, fetched_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            total_reviews = excluded.total_reviews,
            total_positive = excluded.total_positive,
            total_negative = excluded.total_negative,
            positive_ratio = excluded.positive_ratio,
            review_score_desc = excluded.review_score_desc,
            sampled_count = excluded.sampled_count,
            pos_median_playtime_hrs = excluded.pos_median_playtime_hrs,
            neg_median_playtime_hrs = excluded.neg_median_playtime_hrs,
            pos_p90_playtime_hrs = excluded.pos_p90_playtime_hrs,
            low_game_count_pos_ratio = excluded.low_game_count_pos_ratio,
            free_key_pos_ratio = excluded.free_key_pos_ratio,
            review_burstiness_48h = excluded.review_burstiness_48h,
            slop_keyword_neg_ratio = excluded.slop_keyword_neg_ratio,
            median_review_len = excluded.median_review_len,
            raw_sample_json = excluded.raw_sample_json,
            fetched_at = excluded.fetched_at
        """,
        (
            item_id,
            int(summary.get("total_reviews") or 0),
            int(summary.get("total_positive") or 0),
            int(summary.get("total_negative") or 0),
            summary.get("positive_ratio"),
            summary.get("review_score_desc"),
            int(summary.get("sampled_count") or 0),
            summary.get("pos_median_playtime_hrs"),
            summary.get("neg_median_playtime_hrs"),
            summary.get("pos_p90_playtime_hrs"),
            summary.get("low_game_count_pos_ratio"),
            summary.get("free_key_pos_ratio"),
            summary.get("review_burstiness_48h"),
            summary.get("slop_keyword_neg_ratio"),
            summary.get("median_review_len"),
            json.dumps(summary.get("raw_sample")) if summary.get("raw_sample") is not None else None,
            utc_now_iso(),
        ),
    )


def upsert_curator(
    conn: sqlite3.Connection,
    curator_id: str,
    platform: str,
    name: str,
    trust_weight: float = 1.0,
    notes: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO curators (curator_id, platform, name, trust_weight, notes, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(curator_id) DO UPDATE SET
            name = excluded.name,
            trust_weight = excluded.trust_weight,
            notes = excluded.notes,
            updated_at = excluded.updated_at
        """,
        (curator_id, platform, name, float(trust_weight), notes, utc_now_iso()),
    )


def upsert_curator_recommendation(
    conn: sqlite3.Connection,
    curator_id: str,
    item_id: str,
    recommendation_type: str = "recommended",
    blurb: str | None = None,
    recommended_at: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO curator_recommendations (
            curator_id, item_id, recommendation_type, blurb, recommended_at
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(curator_id, item_id) DO UPDATE SET
            recommendation_type = excluded.recommendation_type,
            blurb = excluded.blurb,
            recommended_at = excluded.recommended_at
        """,
        (curator_id, item_id, recommendation_type, blurb, recommended_at),
    )


def add_pairwise_label(
    conn: sqlite3.Connection,
    item_a: str,
    item_b: str,
    winner: str,
    rater: str = "local",
    notes: str | None = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO pairwise_labels (item_a, item_b, winner, rater, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (item_a, item_b, winner, rater, notes, utc_now_iso()),
    )
    return int(cur.lastrowid)


ANCHOR_TIER_SCORES = {
    "high": 85.0,
    "medium": 55.0,
    "low": 25.0,
    "slop": 8.0,
}


def set_anchor_label(
    conn: sqlite3.Connection,
    item_id: str,
    effort_tier: str,
    numeric_score: float | None = None,
    source: str = "manual",
    notes: str | None = None,
) -> None:
    score = ANCHOR_TIER_SCORES[effort_tier] if numeric_score is None else float(numeric_score)
    conn.execute(
        """
        INSERT INTO anchor_labels (item_id, effort_tier, numeric_score, source, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            effort_tier = excluded.effort_tier,
            numeric_score = excluded.numeric_score,
            source = excluded.source,
            notes = excluded.notes,
            created_at = excluded.created_at
        """,
        (item_id, effort_tier, score, source, notes, utc_now_iso()),
    )


def get_db_stats(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [
        "items",
        "steam_games",
        "steam_reviews_summary",
        "curators",
        "curator_recommendations",
        "embeddings",
        "item_features",
        "pairwise_labels",
        "anchor_labels",
        "predictions",
    ]
    return {
        t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        for t in tables
    }
