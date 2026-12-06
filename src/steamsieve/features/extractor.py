"""Full tabular, forensic, publisher-graph, and visual/text feature extraction."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from typing import Any

import httpx
import numpy as np

from steamsieve.config import HTTP_TIMEOUT_SEC, USER_AGENT
from steamsieve.db import normalize_publisher_key, save_embedding, utc_now_iso
from steamsieve.features.embeddings import (
    EmbeddingBackend,
    compute_image_entropy,
    compute_visual_coherence,
    download_image_cached,
)
from steamsieve.features.similarity import compute_catalog_similarity

AI_ART_PATTERN = re.compile(
    r"\b(art|image|images|illustration|sprite|sprites|texture|textures|portrait|"
    r"background|backgrounds|capsule|cover|icon|icons|character|voice|audio|music)\b",
    re.IGNORECASE,
)

SEO_STUFFING_PATTERN = re.compile(
    r"\b(simulator|tycoon|survival|idle|clicker|hentai|waifu|sexy|puzzle|202\d)\b",
    re.IGNORECASE,
)

LLM_BOILERPLATE_PHRASES = (
    "embark on an unforgettable journey",
    "dive into a world of",
    "immerse yourself in",
    "test your skills",
    "unleash your inner",
    "are you ready to",
    "thrilling adventure awaits",
    "stunning visuals",
    "captivating story",
    "endless possibilities",
)

# Features available even on launch day (before reviews/curators accumulate).
# NOTE: Famous-catalog proxy shortcuts (`age_days`, `dlc_count`, `has_trading_cards`,
# `has_website`, `has_support_url`, `has_cloud_saves`, raw `screenshot_count`) are still
# stored in `item_features.features_json` for inspection, but excluded from model features
# because they caused severe distribution-shift overfitting on new indie releases.
COLD_START_FEATURES = [
    "price_usd",
    "is_free",
    "discount_percent",
    "early_access",
    "coming_soon",
    "title_len",
    "title_word_count",
    "title_punct_density",
    "title_seo_hits",
    "short_desc_len",
    "about_len",
    "desc_boilerplate_hits",
    "desc_caps_ratio",
    "language_count",
    "has_demo",
    "demo_count",
    "achievement_count",
    "movie_count",
    "tag_count",
    "category_count",
    "has_controller_support",
    "ai_disclosed",
    "ai_disclosure_len",
    "ai_is_art_assets",
    "dev_equals_pub",
    "pub_total_games_in_db",
    "pub_games_last_365d",
    "pub_games_per_year",
    "pub_ai_disclosed_ratio",
    "pub_other_avg_pos_ratio",
    "pub_other_avg_playtime_hrs",
    "pub_steam_total_games",
    "pub_steam_max_90d_burst",
    "pub_steam_games_per_year",
    "pub_steam_median_gap_days",
    "pub_steam_title_template_ratio",
    "capsule_screenshot_cosine",
    "screenshot_diversity",
    "screenshot_visual_entropy",
    "max_other_pub_text_sim_recent",
    "max_other_pub_img_sim_recent",
    "max_same_pub_img_sim",
]

# NOTE: `metacritic_score`, `trusted_curator_*` (famous-seed proxies), and
# `neg_median_playtime_hrs` / `playtime_pos_neg_ratio` (missing on 100%-positive small indies)
# are stored in `features_json` for inspection but excluded from `POST_LAUNCH_FEATURES`.
POST_LAUNCH_FEATURES = [
    "positive_ratio",
    "pos_median_playtime_hrs",
    "pos_p90_playtime_hrs",
    "low_game_count_pos_ratio",
    "free_key_pos_ratio",
    "review_burstiness_48h",
    "slop_keyword_neg_ratio",
    "median_review_len",
]

# NOTE: Raw popularity volume metrics (`log_total_reviews`, `pub_other_log_max_reviews`)
# are stored in `item_features.features_json` for inspection, but intentionally excluded
# from `ALL_FEATURES` so the model does not equate popularity with craft/effort.
ALL_FEATURES = COLD_START_FEATURES + POST_LAUNCH_FEATURES


def _safe_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def _desc_boilerplate_hits(text: str) -> int:
    lower = text.lower()
    return sum(1 for phrase in LLM_BOILERPLATE_PHRASES if phrase in lower)


def _caps_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def _build_publisher_aggregates(rows: list[sqlite3.Row], now_ts: int) -> dict[str, list[dict[str, Any]]]:
    by_pub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pub = (r["publisher_name"] or "").strip().lower()
        if not pub:
            continue
        by_pub[pub].append(
            {
                "item_id": r["item_id"],
                "release_ts": r["release_ts"],
                "ai_disclosed": int(r["ai_disclosed"] or 0),
                "positive_ratio": r["positive_ratio"],
                "pos_median_playtime_hrs": r["pos_median_playtime_hrs"],
                "total_reviews": int(r["total_reviews"] or 0),
            }
        )
    return by_pub


def _compute_publisher_features(
    item_id: str,
    publisher_name: str | None,
    by_pub: dict[str, list[dict[str, Any]]],
    now_ts: int,
) -> dict[str, float | None]:
    pub = (publisher_name or "").strip().lower()
    entries = by_pub.get(pub, []) if pub else []
    if not entries:
        return {
            "pub_total_games_in_db": 1.0,
            "pub_games_last_365d": 0.0,
            "pub_games_per_year": 1.0,
            "pub_ai_disclosed_ratio": 0.0,
            "pub_other_avg_pos_ratio": None,
            "pub_other_avg_playtime_hrs": None,
            "pub_other_log_max_reviews": None,
        }

    total_games = len(entries)
    year_cutoff = now_ts - 365 * 86400
    last_365 = sum(
        1 for e in entries if e["release_ts"] is not None and int(e["release_ts"]) >= year_cutoff
    )

    timestamps = [int(e["release_ts"]) for e in entries if e["release_ts"] is not None]
    if len(timestamps) >= 2:
        span_years = max((max(timestamps) - min(timestamps)) / (365.25 * 86400.0), 0.25)
        games_per_year = total_games / span_years
    else:
        games_per_year = float(total_games)

    ai_ratio = sum(e["ai_disclosed"] for e in entries) / total_games

    # Exclude self when aggregating publisher review quality to prevent target leakage
    others = [e for e in entries if e["item_id"] != item_id]
    other_pos = [float(e["positive_ratio"]) for e in others if e["positive_ratio"] is not None]
    other_pt = [
        float(e["pos_median_playtime_hrs"])
        for e in others
        if e["pos_median_playtime_hrs"] is not None
    ]
    other_revs = [int(e["total_reviews"]) for e in others if int(e["total_reviews"]) > 0]

    return {
        "pub_total_games_in_db": float(total_games),
        "pub_games_last_365d": float(last_365),
        "pub_games_per_year": float(games_per_year),
        "pub_ai_disclosed_ratio": float(ai_ratio),
        "pub_other_avg_pos_ratio": float(np.mean(other_pos)) if other_pos else None,
        "pub_other_avg_playtime_hrs": float(np.mean(other_pt)) if other_pt else None,
        "pub_other_log_max_reviews": (
            math.log1p(max(other_revs)) if other_revs else None
        ),
    }


def _load_curator_scores(conn: sqlite3.Connection) -> dict[str, tuple[float, int]]:
    rows = conn.execute(
        """
        SELECT cr.item_id, cr.recommendation_type, c.trust_weight
        FROM curator_recommendations cr
        JOIN curators c ON c.curator_id = cr.curator_id
        """
    ).fetchall()
    scores: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        w = float(r["trust_weight"])
        rec_type = r["recommendation_type"]
        if rec_type == "recommended":
            scores[r["item_id"]] += w
        elif rec_type == "not_recommended":
            scores[r["item_id"]] -= w
        counts[r["item_id"]] += 1
    return {iid: (scores[iid], counts[iid]) for iid in counts}


def extract_all_features(
    conn: sqlite3.Connection,
    backend: str = "auto",
    download_images: bool = True,
    max_screenshots_per_game: int = 5,
    force_reembed: bool = False,
    on_progress: Any = None,
) -> int:
    """Compute embeddings, similarity metrics, and full feature vectors for all Steam games."""
    rows = conn.execute(
        """
        SELECT
            i.item_id, i.title, i.creator_name, i.publisher_name, i.release_ts,
            g.is_free, g.price_cents, g.discount_percent, g.coming_soon, g.early_access,
            g.short_description, g.about_the_game, g.developers_json, g.publishers_json,
            g.genres_json, g.categories_json, g.tags_json, g.language_count,
            g.has_demo, g.demo_count, g.dlc_count, g.achievement_count,
            g.movie_count, g.screenshot_count, g.screenshots_json,
            g.header_image, g.capsule_image, g.website, g.support_url,
            g.metacritic_score, g.ai_disclosed, g.ai_disclosure_text,
            r.total_reviews, r.positive_ratio, r.pos_median_playtime_hrs,
            r.neg_median_playtime_hrs, r.pos_p90_playtime_hrs,
            r.low_game_count_pos_ratio, r.free_key_pos_ratio,
            r.review_burstiness_48h, r.slop_keyword_neg_ratio, r.median_review_len
        FROM items i
        JOIN steam_games g ON g.item_id = i.item_id
        LEFT JOIN steam_reviews_summary r ON r.item_id = i.item_id
        WHERE i.platform = 'steam'
        ORDER BY i.item_id
        """
    ).fetchall()

    if not rows:
        return 0

    emb_backend = EmbeddingBackend(backend=backend)
    now_ts = int(time.time())

    # Cache lookup so repeated `extract` runs skip already-embedded items for the same model
    existing_embs: dict[tuple[str, str], str] = {}
    existing_vis: dict[str, dict[str, float | None]] = {}
    if not force_reembed:
        for er in conn.execute("SELECT item_id, kind, model_name FROM embeddings").fetchall():
            existing_embs[(er["item_id"], er["kind"])] = er["model_name"]
        for fr in conn.execute("SELECT item_id, features_json FROM item_features").fetchall():
            try:
                fdict = json.loads(fr["features_json"])
            except Exception:
                continue
            existing_vis[fr["item_id"]] = {
                "capsule_screenshot_cosine": fdict.get("capsule_screenshot_cosine"),
                "screenshot_diversity": fdict.get("screenshot_diversity"),
                "screenshot_visual_entropy": fdict.get("screenshot_visual_entropy"),
            }

    # 1. Incremental batch text embeddings
    text_rows_to_embed = [
        r
        for r in rows
        if force_reembed
        or existing_embs.get((r["item_id"], "text_desc")) != emb_backend.active_text_model_name
    ]
    if text_rows_to_embed:
        texts = []
        for r in text_rows_to_embed:
            tags = " ".join(_safe_json_list(r["tags_json"]))
            genres = " ".join(_safe_json_list(r["genres_json"]))
            combined = " ".join(
                part
                for part in [r["title"], r["short_description"], r["about_the_game"], genres, tags]
                if part
            )
            texts.append(combined[:2500])

        text_vecs = emb_backend.embed_texts(texts)
        for r, vec in zip(text_rows_to_embed, text_vecs):
            save_embedding(conn, r["item_id"], "text_desc", emb_backend.active_text_model_name, vec)

    # 2. Incremental image embeddings & intra-game visual coherence
    visual_metrics: dict[str, dict[str, float | None]] = {}
    active_img_model = emb_backend.active_image_model_name
    http_client = (
        httpx.Client(
            timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        if download_images
        else None
    )
    try:
        for idx, r in enumerate(rows, start=1):
            item_id = r["item_id"]
            appid_str = item_id.split(":", 1)[-1]
            vis: dict[str, float | None] = {
                "capsule_screenshot_cosine": None,
                "screenshot_diversity": None,
                "screenshot_visual_entropy": None,
            }

            if download_images and http_client is not None:
                cap_url = r["header_image"] or r["capsule_image"]
                ss_entries = _safe_json_list(r["screenshots_json"])[:max_screenshots_per_game]
                has_cap = bool(cap_url)
                has_ss = any(
                    isinstance(e, dict) and (e.get("thumbnail") or e.get("full"))
                    for e in ss_entries
                )
                cap_cached = (not has_cap) or (
                    existing_embs.get((item_id, "img_capsule")) == active_img_model
                )
                ss_cached = (not has_ss) or (
                    existing_embs.get((item_id, "img_screenshot_mean")) == active_img_model
                )

                if not force_reembed and cap_cached and ss_cached and item_id in existing_vis:
                    vis = dict(existing_vis[item_id])
                else:
                    cap_img = (
                        download_image_cached(cap_url, appid_str, client=http_client)
                        if cap_url
                        else None
                    )
                    ss_imgs = []
                    for entry in ss_entries:
                        url = (
                            entry.get("thumbnail") or entry.get("full")
                            if isinstance(entry, dict)
                            else None
                        )
                        if url:
                            im = download_image_cached(url, appid_str, client=http_client)
                            if im is not None:
                                ss_imgs.append(im)

                    cap_vec = emb_backend.embed_images([cap_img])[0] if cap_img is not None else None
                    ss_vecs = emb_backend.embed_images(ss_imgs) if ss_imgs else []

                    if cap_vec is not None:
                        save_embedding(conn, item_id, "img_capsule", active_img_model, cap_vec)
                    if ss_vecs:
                        mean_ss = np.mean(np.stack(ss_vecs, axis=0), axis=0)
                        save_embedding(
                            conn, item_id, "img_screenshot_mean", active_img_model, mean_ss
                        )
                        vis["screenshot_visual_entropy"] = float(
                            np.mean([compute_image_entropy(im) for im in ss_imgs])
                        )

                    coherence = compute_visual_coherence(cap_vec, ss_vecs)
                    vis.update(coherence)
            elif not force_reembed and item_id in existing_vis:
                # Preserve previously extracted visual metrics when refreshing tabular features with --no-images
                vis = dict(existing_vis[item_id])

            visual_metrics[item_id] = vis
            if on_progress:
                on_progress(idx, len(rows), item_id)
    finally:
        if http_client is not None:
            http_client.close()

    conn.commit()

    # 3. Cross-catalog similarity
    sim_metrics = compute_catalog_similarity(conn)

    # 4. Publisher & Curator aggregates
    by_pub = _build_publisher_aggregates(rows, now_ts)
    curator_map = _load_curator_scores(conn)
    pub_profile_map: dict[str, sqlite3.Row] = {
        r["publisher_key"]: r
        for r in conn.execute("SELECT * FROM publisher_profiles").fetchall()
    }

    # 5. Assemble and store tabular feature rows
    updated_at = utc_now_iso()
    for r in rows:
        item_id = r["item_id"]
        title = r["title"] or ""
        short_desc = r["short_description"] or ""
        about = r["about_the_game"] or ""
        full_desc = f"{short_desc} {about}".strip()
        categories = _safe_json_list(r["categories_json"])
        tags = _safe_json_list(r["tags_json"])
        cats_lower = {str(c).lower() for c in categories}

        age_days = (
            max((now_ts - int(r["release_ts"])) / 86400.0, 0.0)
            if r["release_ts"] is not None
            else None
        )
        price_usd = (
            0.0
            if r["is_free"]
            else (float(r["price_cents"]) / 100.0 if r["price_cents"] is not None else None)
        )

        pub_feats = _compute_publisher_features(item_id, r["publisher_name"], by_pub, now_ts)
        pub_prof = pub_profile_map.get(normalize_publisher_key(r["publisher_name"]))
        if pub_prof is not None:
            pub_steam_feats: dict[str, float | None] = {
                "pub_steam_total_games": float(pub_prof["steam_total_games"]),
                "pub_steam_max_90d_burst": float(pub_prof["recent_90d_burst"]),
                "pub_steam_games_per_year": (
                    float(pub_prof["games_per_year"])
                    if pub_prof["games_per_year"] is not None
                    else None
                ),
                "pub_steam_median_gap_days": (
                    float(pub_prof["median_gap_days"])
                    if pub_prof["median_gap_days"] is not None
                    else None
                ),
                "pub_steam_title_template_ratio": float(pub_prof["title_template_ratio"] or 0.0),
            }
        else:
            pub_steam_feats = {
                "pub_steam_total_games": None,
                "pub_steam_max_90d_burst": None,
                "pub_steam_games_per_year": None,
                "pub_steam_median_gap_days": None,
                "pub_steam_title_template_ratio": None,
            }
        vis_feats = visual_metrics.get(item_id, {})
        sim_feats = sim_metrics.get(item_id, {})
        cur_score, cur_count = curator_map.get(item_id, (0.0, 0))

        pos_pt = r["pos_median_playtime_hrs"]
        neg_pt = r["neg_median_playtime_hrs"]
        # Do not leave neg_median_playtime_hrs as NaN on 100%-positive games with zero negative reviews
        if pos_pt is not None and neg_pt is None:
            neg_pt = pos_pt
        pt_ratio = (
            float(pos_pt) / max(float(neg_pt), 0.1)
            if pos_pt is not None and neg_pt is not None
            else None
        )
        ai_text = r["ai_disclosure_text"] or ""
        dev_name = (r["creator_name"] or "").strip().lower()
        pub_name = (r["publisher_name"] or "").strip().lower()

        punct_count = sum(1 for c in title if c in ":-/|!@#")

        feats: dict[str, float | None] = {
            "price_usd": price_usd,
            "is_free": float(int(r["is_free"] or 0)),
            "discount_percent": float(int(r["discount_percent"] or 0)),
            "early_access": float(int(r["early_access"] or 0)),
            "coming_soon": float(int(r["coming_soon"] or 0)),
            "age_days": age_days,
            "title_len": float(len(title)),
            "title_word_count": float(len(title.split())),
            "title_punct_density": punct_count / max(len(title), 1),
            "title_seo_hits": float(len(SEO_STUFFING_PATTERN.findall(title))),
            "short_desc_len": float(len(short_desc)),
            "about_len": float(len(about)),
            "desc_boilerplate_hits": float(_desc_boilerplate_hits(full_desc)),
            "desc_caps_ratio": _caps_ratio(full_desc),
            "language_count": float(int(r["language_count"] or 0)),
            "has_demo": float(int(r["has_demo"] or 0)),
            "demo_count": float(int(r["demo_count"] or 0)),
            "dlc_count": float(int(r["dlc_count"] or 0)),
            "achievement_count": float(int(r["achievement_count"] or 0)),
            "movie_count": float(int(r["movie_count"] or 0)),
            "screenshot_count": float(int(r["screenshot_count"] or 0)),
            "tag_count": float(len(tags)),
            "category_count": float(len(categories)),
            "has_website": float(1 if r["website"] else 0),
            "has_support_url": float(1 if r["support_url"] else 0),
            "has_controller_support": float(
                1 if any("controller" in c for c in cats_lower) else 0
            ),
            "has_cloud_saves": float(1 if "steam cloud" in cats_lower else 0),
            "has_trading_cards": float(1 if "steam trading cards" in cats_lower else 0),
            "ai_disclosed": float(int(r["ai_disclosed"] or 0)),
            "ai_disclosure_len": float(len(ai_text)),
            "ai_is_art_assets": float(1 if (ai_text and AI_ART_PATTERN.search(ai_text)) else 0),
            "dev_equals_pub": float(1 if (dev_name and dev_name == pub_name) else 0),
            **pub_feats,
            **pub_steam_feats,
            "capsule_screenshot_cosine": vis_feats.get("capsule_screenshot_cosine"),
            "screenshot_diversity": vis_feats.get("screenshot_diversity"),
            "screenshot_visual_entropy": vis_feats.get("screenshot_visual_entropy"),
            "max_other_pub_text_sim_recent": sim_feats.get("max_other_pub_text_sim_recent"),
            "max_other_pub_img_sim_recent": sim_feats.get("max_other_pub_img_sim_recent"),
            "max_same_pub_img_sim": sim_feats.get("max_same_pub_img_sim"),
            "metacritic_score": (
                float(r["metacritic_score"]) if r["metacritic_score"] is not None else None
            ),
            "trusted_curator_score": float(cur_score),
            "trusted_curator_count": float(cur_count),
            "log_total_reviews": (
                math.log1p(int(r["total_reviews"]))
                if r["total_reviews"] is not None
                else None
            ),
            "positive_ratio": (
                float(r["positive_ratio"]) if r["positive_ratio"] is not None else None
            ),
            "pos_median_playtime_hrs": float(pos_pt) if pos_pt is not None else None,
            "neg_median_playtime_hrs": float(neg_pt) if neg_pt is not None else None,
            "pos_p90_playtime_hrs": (
                float(r["pos_p90_playtime_hrs"]) if r["pos_p90_playtime_hrs"] is not None else None
            ),
            "playtime_pos_neg_ratio": pt_ratio,
            "low_game_count_pos_ratio": (
                float(r["low_game_count_pos_ratio"])
                if r["low_game_count_pos_ratio"] is not None
                else None
            ),
            "free_key_pos_ratio": (
                float(r["free_key_pos_ratio"]) if r["free_key_pos_ratio"] is not None else None
            ),
            "review_burstiness_48h": (
                float(r["review_burstiness_48h"])
                if r["review_burstiness_48h"] is not None
                else None
            ),
            "slop_keyword_neg_ratio": (
                float(r["slop_keyword_neg_ratio"])
                if r["slop_keyword_neg_ratio"] is not None
                else None
            ),
            "median_review_len": (
                float(r["median_review_len"]) if r["median_review_len"] is not None else None
            ),
        }

        conn.execute(
            """
            INSERT INTO item_features (item_id, features_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                features_json = excluded.features_json,
                updated_at = excluded.updated_at
            """,
            (item_id, json.dumps(feats), updated_at),
        )

    conn.commit()
    return len(rows)
