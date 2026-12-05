"""Tests for publisher-grouped CV, OOF embedding probes, evaluate report, and incremental extraction."""

from pathlib import Path

import numpy as np

from steamsieve.db import (
    db_session,
    init_db,
    set_anchor_label,
    upsert_review_summary,
    upsert_steam_game,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.model.probes import make_cv_splits
from steamsieve.model.score import score_all_items
from steamsieve.model.train import evaluate_cv_models, train_effort_models


def test_make_cv_splits_keeps_publishers_grouped() -> None:
    groups = [
        "pub:alpha",
        "pub:alpha",
        "pub:alpha",
        "pub:beta",
        "pub:beta",
        "pub:gamma",
        "pub:gamma",
        "pub:delta",
        "pub:epsilon",
        "pub:zeta",
    ]
    splits, strategy, n_groups = make_cv_splits(len(groups), groups=groups)
    assert strategy == "group_kfold_publisher"
    assert n_groups == 6
    assert len(splits) >= 2
    for tr_idx, va_idx in splits:
        tr_pubs = {groups[i] for i in tr_idx}
        va_pubs = {groups[i] for i in va_idx}
        assert tr_pubs.isdisjoint(va_pubs)


def test_grouped_cv_evaluate_and_incremental_extract(tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "eval.db")
    model_file = tmp_path / "model.joblib"

    with db_session(db_file) as conn:
        # 6 distinct high-effort publishers, 6 distinct medium publishers, 6 distinct slop publishers
        for i in range(1, 7):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 100 + i,
                    "title": f"Artisan Tactics {i}",
                    "developers": [f"CraftStudio {i}"],
                    "publishers": [f"CraftStudio {i}"],
                    "price_cents": 2499,
                    "release_ts": 1_700_000_000 + i * 86400 * 10,
                    "short_description": f"Handcrafted deep tactical strategy RPG with original pixel art #{i}.",
                    "about_the_game": "Original systems, hand-drawn levels, custom soundtrack, modding support. " * 5,
                    "genres": ["Strategy", "RPG"],
                    "categories": ["Single-player", "Steam Cloud", "Full controller support"],
                    "tags": ["Tactical", "Hand-drawn", "RPG"],
                    "language_count": 7,
                    "has_demo": True,
                    "achievement_count": 40,
                    "movie_count": 2,
                    "screenshot_count": 8,
                    "website": f"https://craft{i}.example.com",
                    "support_url": f"https://craft{i}.example.com/help",
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 120,
                    "total_positive": 112,
                    "total_negative": 8,
                    "positive_ratio": 0.93,
                    "sampled_count": 40,
                    "pos_median_playtime_hrs": 16.0,
                    "neg_median_playtime_hrs": 3.0,
                    "pos_p90_playtime_hrs": 55.0,
                    "low_game_count_pos_ratio": 0.05,
                    "free_key_pos_ratio": 0.02,
                    "review_burstiness_48h": 0.10,
                    "slop_keyword_neg_ratio": 0.0,
                    "median_review_len": 280.0,
                },
            )
            set_anchor_label(conn, iid, "high", numeric_score=88.0)

        for i in range(1, 7):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 200 + i,
                    "title": f"Budget Arcade Runner {i}",
                    "developers": [f"MidStudio {i}"],
                    "publishers": [f"MidStudio {i}"],
                    "price_cents": 999,
                    "release_ts": 1_710_000_000 + i * 86400 * 10,
                    "short_description": f"A modest straightforward arcade action game with solid controls #{i}.",
                    "about_the_game": "Includes 15 stages, leaderboards, and basic controller support. " * 2,
                    "genres": ["Action", "Indie"],
                    "categories": ["Single-player"],
                    "tags": ["Arcade", "Indie"],
                    "language_count": 2,
                    "has_demo": False,
                    "achievement_count": 12,
                    "movie_count": 1,
                    "screenshot_count": 5,
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 40,
                    "total_positive": 30,
                    "total_negative": 10,
                    "positive_ratio": 0.75,
                    "sampled_count": 30,
                    "pos_median_playtime_hrs": 3.5,
                    "neg_median_playtime_hrs": 1.2,
                    "pos_p90_playtime_hrs": 9.0,
                    "low_game_count_pos_ratio": 0.15,
                    "free_key_pos_ratio": 0.10,
                    "review_burstiness_48h": 0.25,
                    "slop_keyword_neg_ratio": 0.05,
                    "median_review_len": 110.0,
                },
            )
            set_anchor_label(conn, iid, "medium", numeric_score=55.0)

        for i in range(1, 7):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 300 + i,
                    "title": f"Waifu Clicker Simulator 2026 #{i}",
                    "developers": [f"FlipFactory {i}"],
                    "publishers": [f"FlipFactory {i}"],
                    "price_cents": 99,
                    "release_ts": 1_750_000_000 + i * 86400 * 2,
                    "short_description": "Embark on an unforgettable journey! Endless possibilities and stunning visuals!",
                    "about_the_game": "Unleash your inner champion in this captivating story!",
                    "genres": ["Casual"],
                    "categories": ["Single-player"],
                    "tags": ["Clicker"],
                    "language_count": 1,
                    "has_demo": False,
                    "achievement_count": 0,
                    "movie_count": 0,
                    "screenshot_count": 3,
                    "ai_disclosed": True,
                    "ai_disclosure_text": "All art, sprites, and backgrounds generated by AI.",
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 15,
                    "total_positive": 8,
                    "total_negative": 7,
                    "positive_ratio": 0.53,
                    "sampled_count": 15,
                    "pos_median_playtime_hrs": 0.2,
                    "neg_median_playtime_hrs": 0.15,
                    "pos_p90_playtime_hrs": 0.5,
                    "low_game_count_pos_ratio": 0.70,
                    "free_key_pos_ratio": 0.75,
                    "review_burstiness_48h": 0.85,
                    "slop_keyword_neg_ratio": 0.80,
                    "median_review_len": 25.0,
                },
            )
            set_anchor_label(conn, iid, "slop", numeric_score=8.0)

        # First extraction computes text embeddings
        assert extract_all_features(conn, backend="fast", download_images=False) == 18
        ts_before = dict(
            conn.execute("SELECT item_id, updated_at FROM embeddings WHERE kind = 'text_desc'").fetchall()
        )
        assert len(ts_before) == 18

        # Second incremental extraction should skip re-embedding existing items
        assert extract_all_features(conn, backend="fast", download_images=False, force_reembed=False) == 18
        ts_after = dict(
            conn.execute("SELECT item_id, updated_at FROM embeddings WHERE kind = 'text_desc'").fetchall()
        )
        assert ts_before == ts_after

        # Forced extraction recomputes embeddings
        assert extract_all_features(conn, backend="fast", download_images=False, force_reembed=True) == 18

        eval_report = evaluate_cv_models(conn)
        assert eval_report["n_labeled"] == 18
        assert eval_report["n_groups"] == 18
        assert eval_report["full_cv"]["cv_strategy"] == "group_kfold_publisher"
        assert eval_report["full_cv"]["cv_mae"] is not None
        assert eval_report["cold_cv"]["cv_mae"] is not None
        assert "emb_text_effort_probe" in eval_report["probe_cv"]
        tiers_present = {row["tier"] for row in eval_report["per_tier"]}
        assert tiers_present == {"high", "medium", "slop"}
        assert len(eval_report["oof_records"]) == 18

        train_report = train_effort_models(conn, model_path=model_file)
        assert "text_desc" in train_report["active_probes"]
        assert score_all_items(conn, model_path=model_file) == 18

        preds = {
            r["item_id"]: r["effort_score"]
            for r in conn.execute("SELECT item_id, effort_score FROM predictions").fetchall()
        }
        high_mean = np.mean([preds[f"steam:{100 + i}"] for i in range(1, 7)])
        med_mean = np.mean([preds[f"steam:{200 + i}"] for i in range(1, 7)])
        slop_mean = np.mean([preds[f"steam:{300 + i}"] for i in range(1, 7)])
        assert high_mean > med_mean > slop_mean
