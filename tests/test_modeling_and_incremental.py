"""Tests for publisher-grouped CV, OOF logistic probes, classification evaluate, and incremental extract."""

from pathlib import Path

import numpy as np

from steamsieve.db import (
    db_session,
    init_db,
    set_earnestness_label,
    upsert_review_summary,
    upsert_steam_game,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.model.probes import make_cv_splits
from steamsieve.model.score import score_all_items
from steamsieve.model.train import evaluate_cv_models, train_earnestness_models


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
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 0], dtype=np.int64)
    splits, strategy, n_groups = make_cv_splits(len(groups), groups=groups, y=y)
    assert strategy == "stratified_group_kfold_publisher"
    assert n_groups == 6
    assert len(splits) >= 2
    for tr_idx, va_idx in splits:
        tr_pubs = {groups[i] for i in tr_idx}
        va_pubs = {groups[i] for i in va_idx}
        assert tr_pubs.isdisjoint(va_pubs)
        assert len(np.unique(y[tr_idx])) == 2


def test_grouped_cv_evaluate_and_incremental_extract(tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "eval.db")
    model_file = tmp_path / "model.joblib"

    with db_session(db_file) as conn:
        # 8 distinct earnest publishers
        for i in range(1, 9):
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
            set_earnestness_label(conn, iid, "earnest")

        # 3 borderline publishers (held out from binary fit, scored in evaluate)
        for i in range(1, 4):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 200 + i,
                    "title": f"Rushed Licensed Cash-In {i}",
                    "developers": [f"MidStudio {i}"],
                    "publishers": [f"MidStudio {i}"],
                    "price_cents": 1999,
                    "release_ts": 1_710_000_000 + i * 86400 * 10,
                    "short_description": f"A rough rushed commercial tie-in action game #{i}.",
                    "about_the_game": "Includes 5 levels and basic controller support. " * 2,
                    "genres": ["Action"],
                    "categories": ["Single-player"],
                    "tags": ["Action"],
                    "language_count": 2,
                    "has_demo": False,
                    "achievement_count": 10,
                    "movie_count": 1,
                    "screenshot_count": 5,
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 40,
                    "total_positive": 18,
                    "total_negative": 22,
                    "positive_ratio": 0.45,
                    "sampled_count": 30,
                    "pos_median_playtime_hrs": 2.5,
                    "neg_median_playtime_hrs": 1.2,
                    "pos_p90_playtime_hrs": 6.0,
                    "low_game_count_pos_ratio": 0.15,
                    "free_key_pos_ratio": 0.10,
                    "review_burstiness_48h": 0.35,
                    "slop_keyword_neg_ratio": 0.20,
                    "median_review_len": 110.0,
                },
            )
            set_earnestness_label(conn, iid, "borderline", reject_reason="cash_grab")

        # 8 distinct reject publishers (4 asset_flip, 4 idle_farm)
        for i in range(1, 9):
            reason = "asset_flip" if i <= 4 else "idle_farm"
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
            set_earnestness_label(conn, iid, "reject", reject_reason=reason)

        # First extraction computes text embeddings
        assert extract_all_features(conn, backend="fast", download_images=False) == 19
        ts_before = dict(
            conn.execute("SELECT item_id, updated_at FROM embeddings WHERE kind = 'text_desc'").fetchall()
        )
        assert len(ts_before) == 19

        # Second incremental extraction should skip re-embedding existing items
        assert extract_all_features(conn, backend="fast", download_images=False, force_reembed=False) == 19
        ts_after = dict(
            conn.execute("SELECT item_id, updated_at FROM embeddings WHERE kind = 'text_desc'").fetchall()
        )
        assert ts_before == ts_after

        # Forced extraction recomputes embeddings
        assert extract_all_features(conn, backend="fast", download_images=False, force_reembed=True) == 19

        eval_report = evaluate_cv_models(conn)
        assert eval_report["n_labeled"] == 16  # 8 earnest + 8 reject; 3 borderline held out
        assert eval_report["n_earnest"] == 8
        assert eval_report["n_reject"] == 8
        assert eval_report["n_borderline"] == 3
        assert eval_report["n_groups"] == 16
        assert eval_report["full_cv"]["cv_strategy"] == "stratified_group_kfold_publisher"
        assert eval_report["full_cv"]["roc_auc"] is not None
        assert eval_report["full_cv"]["roc_auc"] > 0.90
        assert eval_report["full_cv"]["reject_pr_auc"] > 0.90
        assert eval_report["cold_cv"]["roc_auc"] is not None
        assert "emb_text_earnest_probe" in eval_report["probe_cv"]

        reasons_present = {row["reason"] for row in eval_report["per_reason"]}
        assert reasons_present == {"asset_flip", "idle_farm"}
        assert len(eval_report["threshold_tradeoffs"]) >= 5
        assert eval_report["borderline_summary"] is not None
        assert eval_report["borderline_summary"]["count"] == 3
        assert len(eval_report["oof_records"]) == 16

        train_report = train_earnestness_models(conn, model_path=model_file)
        assert "text_desc" in train_report["active_probes"]
        assert score_all_items(conn, model_path=model_file) == 19

        preds = {
            r["item_id"]: (r["p_earnest"], r["verdict"], r["effort_score"])
            for r in conn.execute(
                "SELECT item_id, p_earnest, verdict, effort_score FROM predictions"
            ).fetchall()
        }
        earnest_mean = np.mean([preds[f"steam:{100 + i}"][0] for i in range(1, 9)])
        reject_mean = np.mean([preds[f"steam:{300 + i}"][0] for i in range(1, 9)])
        assert earnest_mean > 0.75
        assert reject_mean < 0.25
        assert all(preds[f"steam:{100 + i}"][1] == "PASS" for i in range(1, 9))
        assert all(preds[f"steam:{300 + i}"][1] == "FILTER" for i in range(1, 9))
