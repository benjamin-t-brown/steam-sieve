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

CREATE TABLE IF NOT EXISTS publisher_profiles (
    publisher_key TEXT PRIMARY KEY,
    publisher_name TEXT NOT NULL,
    steam_total_games INTEGER NOT NULL DEFAULT 0,
    sampled_count INTEGER NOT NULL DEFAULT 0,
    recent_90d_burst INTEGER NOT NULL DEFAULT 0,
    recent_365d_count INTEGER NOT NULL DEFAULT 0,
    games_per_year REAL,
    median_gap_days REAL,
    title_template_ratio REAL NOT NULL DEFAULT 0.0,
    sample_titles_json TEXT,
    fetched_at TEXT NOT NULL
);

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

CREATE TABLE IF NOT EXISTS earnestness_labels (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    label TEXT NOT NULL CHECK (label IN ('earnest', 'borderline', 'reject')),
    reject_reason TEXT,
    needs_revisit INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'manual',
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_earnestness_label ON earnestness_labels(label);

CREATE TABLE IF NOT EXISTS ai_reviews (
    item_id TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    reviewer TEXT NOT NULL DEFAULT 'ai',
    model_name TEXT,
    reasoning_effort TEXT,
    label TEXT NOT NULL CHECK (label IN ('earnest', 'borderline', 'reject')),
    reject_reason TEXT,
    confidence REAL,
    rationale TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (item_id, reviewer)
);

CREATE INDEX IF NOT EXISTS idx_ai_reviews_reviewer ON ai_reviews(reviewer);
CREATE INDEX IF NOT EXISTS idx_ai_reviews_label ON ai_reviews(label);

CREATE TABLE IF NOT EXISTS predictions (
    item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
    effort_score REAL NOT NULL,
    cold_start_score REAL,
    p_earnest REAL,
    p_earnest_full REAL,
    p_earnest_cold REAL,
    verdict TEXT,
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


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Apply idempotent schema migrations for existing SQLite databases."""
    pred_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()
    }
    additions = [
        ("p_earnest", "REAL"),
        ("p_earnest_full", "REAL"),
        ("p_earnest_cold", "REAL"),
        ("verdict", "TEXT"),
    ]
    for col, col_type in additions:
        if col not in pred_cols:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} {col_type}")

    ai_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(ai_reviews)").fetchall()
    }
    for col, col_type in (("model_name", "TEXT"), ("reasoning_effort", "TEXT")):
        if ai_cols and col not in ai_cols:
            conn.execute(f"ALTER TABLE ai_reviews ADD COLUMN {col} {col_type}")

    # Lift legacy single-value CHECK constraint on earnestness_labels.reject_reason
    # so multiple comma-separated reasons and new tags (e.g. low_effort_derivation) are allowed.
    tbl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'earnestness_labels'"
    ).fetchone()
    if tbl_row and tbl_row["sql"] and "reject_reason IN (" in tbl_row["sql"]:
        conn.execute(
            """
            CREATE TABLE earnestness_labels_new (
                item_id TEXT PRIMARY KEY REFERENCES items(item_id) ON DELETE CASCADE,
                label TEXT NOT NULL CHECK (label IN ('earnest', 'borderline', 'reject')),
                reject_reason TEXT,
                needs_revisit INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'manual',
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO earnestness_labels_new (item_id, label, reject_reason, source, notes, created_at)
            SELECT item_id, label, reject_reason, source, notes, created_at FROM earnestness_labels
            """
        )
        conn.execute("DROP TABLE earnestness_labels")
        conn.execute("ALTER TABLE earnestness_labels_new RENAME TO earnestness_labels")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_earnestness_label ON earnestness_labels(label)"
        )

    el_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(earnestness_labels)").fetchall()
    }
    if el_cols and "needs_revisit" not in el_cols:
        conn.execute(
            "ALTER TABLE earnestness_labels ADD COLUMN needs_revisit INTEGER NOT NULL DEFAULT 0"
        )


def init_db(db_path: Path | None = None) -> Path:
    target = ensure_data_dirs(db_path)
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
        _migrate_schema(conn)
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


EARNESTNESS_LABELS: tuple[str, ...] = ("earnest", "borderline", "reject")
REJECT_REASONS: tuple[str, ...] = (
    "asset_flip",
    "cash_grab",
    "ai_clone",
    "unrefined_ai_overuse",
    "low_effort_derivation",
    "thin_prototype",
    "joke_or_test",
    "idle_farm",
    "other",
)
VERDICTS: tuple[str, ...] = ("PASS", "REVIEW", "FILTER")

LEGACY_TIER_TO_EARNESTNESS: dict[str, str] = {
    "high": "earnest",
    "medium": "earnest",
    "low": "borderline",
    "slop": "reject",
}


def parse_reject_reasons(
    raw: str | list[str] | tuple[str, ...] | None,
    *,
    strict: bool = True,
) -> list[str]:
    """Parse one or more reject reasons (string, comma/pipe-delimited string, or list) into canonical order."""
    if raw is None:
        return []
    tokens: list[str] = []
    items = [raw] if isinstance(raw, str) else list(raw)
    for item in items:
        if item is None:
            continue
        for part in str(item).replace("|", ",").replace(";", ",").split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)

    valid_set = set(REJECT_REASONS)
    seen: set[str] = set()
    for tok in tokens:
        if tok not in valid_set:
            if strict:
                raise ValueError(
                    f"Invalid reject_reason '{tok}'. Must be one of {REJECT_REASONS}."
                )
            continue
        seen.add(tok)
    return [r for r in REJECT_REASONS if r in seen]


def format_reject_reasons(
    raw: str | list[str] | tuple[str, ...] | None,
    *,
    strict: bool = True,
) -> str | None:
    """Normalize one or more reject reasons to a canonical comma-separated string (or None)."""
    parsed = parse_reject_reasons(raw, strict=strict)
    return ",".join(parsed) if parsed else None


def set_earnestness_label(
    conn: sqlite3.Connection,
    item_id: str,
    label: str,
    reject_reason: str | list[str] | tuple[str, ...] | None = None,
    needs_revisit: bool = False,
    source: str = "manual",
    notes: str | None = None,
) -> None:
    norm_label = label.strip().lower()
    if norm_label not in EARNESTNESS_LABELS:
        raise ValueError(f"Invalid earnestness label '{label}'. Must be one of {EARNESTNESS_LABELS}.")
    norm_reason = format_reject_reasons(reject_reason, strict=True)
    if norm_label == "earnest":
        norm_reason = None
    conn.execute(
        """
        INSERT INTO earnestness_labels (
            item_id, label, reject_reason, needs_revisit, source, notes, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            label = excluded.label,
            reject_reason = excluded.reject_reason,
            needs_revisit = excluded.needs_revisit,
            source = excluded.source,
            notes = excluded.notes,
            created_at = excluded.created_at
        """,
        (item_id, norm_label, norm_reason, int(bool(needs_revisit)), source, notes, utc_now_iso()),
    )


def delete_earnestness_label(conn: sqlite3.Connection, item_id: str) -> bool:
    cur = conn.execute("DELETE FROM earnestness_labels WHERE item_id = ?", (item_id,))
    return cur.rowcount > 0


def set_ai_review(
    conn: sqlite3.Connection,
    item_id: str,
    label: str,
    reject_reason: str | list[str] | tuple[str, ...] | None = None,
    reviewer: str = "ai",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    confidence: float | None = None,
    rationale: str | None = None,
) -> None:
    norm_label = label.strip().lower()
    if norm_label not in EARNESTNESS_LABELS:
        raise ValueError(
            f"Invalid earnestness label '{label}'. Must be one of {EARNESTNESS_LABELS}."
        )
    norm_reason = format_reject_reasons(reject_reason, strict=True)
    if norm_label == "earnest":
        norm_reason = None
    norm_reviewer = (reviewer or "ai").strip() or "ai"
    norm_model = (model_name or "").strip() or None
    norm_effort = (reasoning_effort or "").strip().lower() or None
    norm_conf: float | None = None
    if confidence is not None:
        norm_conf = float(min(max(float(confidence), 0.0), 1.0))
    conn.execute(
        """
        INSERT INTO ai_reviews (
            item_id, reviewer, model_name, reasoning_effort,
            label, reject_reason, confidence, rationale, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id, reviewer) DO UPDATE SET
            model_name = excluded.model_name,
            reasoning_effort = excluded.reasoning_effort,
            label = excluded.label,
            reject_reason = excluded.reject_reason,
            confidence = excluded.confidence,
            rationale = excluded.rationale,
            created_at = excluded.created_at
        """,
        (
            item_id,
            norm_reviewer,
            norm_model,
            norm_effort,
            norm_label,
            norm_reason,
            norm_conf,
            (rationale or "").strip() or None,
            utc_now_iso(),
        ),
    )


def delete_ai_review(
    conn: sqlite3.Connection, item_id: str, reviewer: str | None = None
) -> int:
    if reviewer is None:
        cur = conn.execute("DELETE FROM ai_reviews WHERE item_id = ?", (item_id,))
    else:
        cur = conn.execute(
            "DELETE FROM ai_reviews WHERE item_id = ? AND reviewer = ?",
            (item_id, reviewer),
        )
    return cur.rowcount


def normalize_publisher_key(publisher_name: str | None) -> str:
    return (publisher_name or "").strip().lower()


def upsert_publisher_profile(conn: sqlite3.Connection, profile: dict[str, Any]) -> None:
    pub_name = (profile.get("publisher_name") or "").strip()
    pub_key = normalize_publisher_key(profile.get("publisher_key") or pub_name)
    if not pub_key:
        return
    conn.execute(
        """
        INSERT INTO publisher_profiles (
            publisher_key, publisher_name, steam_total_games, sampled_count,
            recent_90d_burst, recent_365d_count, games_per_year, median_gap_days,
            title_template_ratio, sample_titles_json, fetched_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(publisher_key) DO UPDATE SET
            publisher_name = excluded.publisher_name,
            steam_total_games = excluded.steam_total_games,
            sampled_count = excluded.sampled_count,
            recent_90d_burst = excluded.recent_90d_burst,
            recent_365d_count = excluded.recent_365d_count,
            games_per_year = excluded.games_per_year,
            median_gap_days = excluded.median_gap_days,
            title_template_ratio = excluded.title_template_ratio,
            sample_titles_json = excluded.sample_titles_json,
            fetched_at = excluded.fetched_at
        """,
        (
            pub_key,
            pub_name or pub_key,
            int(profile.get("steam_total_games") or 0),
            int(profile.get("sampled_count") or 0),
            int(profile.get("recent_90d_burst") or 0),
            int(profile.get("recent_365d_count") or 0),
            profile.get("games_per_year"),
            profile.get("median_gap_days"),
            float(profile.get("title_template_ratio") or 0.0),
            json.dumps(profile.get("sample_titles") or []),
            utc_now_iso(),
        ),
    )


def get_db_stats(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [
        "items",
        "steam_games",
        "steam_reviews_summary",
        "publisher_profiles",
        "curators",
        "curator_recommendations",
        "embeddings",
        "item_features",
        "earnestness_labels",
        "ai_reviews",
        "pairwise_labels",
        "anchor_labels",
        "predictions",
    ]
    return {
        t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        for t in tables
    }
