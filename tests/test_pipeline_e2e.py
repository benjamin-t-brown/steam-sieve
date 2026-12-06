"""End-to-end integration test: ingest -> extract -> label -> train -> score -> web API."""

from pathlib import Path

from fastapi.testclient import TestClient

from steamsieve.db import (
    db_session,
    init_db,
    set_earnestness_label,
    upsert_curator,
    upsert_curator_recommendation,
    upsert_review_summary,
    upsert_steam_game,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.labeling.web import create_app
from steamsieve.model.score import score_all_items
from steamsieve.model.train import train_earnestness_models


def test_end_to_end_pipeline_separates_craft_from_slop(tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "e2e.db")
    model_file = tmp_path / "effort_model.joblib"

    with db_session(db_file) as conn:
        upsert_curator(conn, "cur1", "steam", "Trusted Indie Critic", trust_weight=1.5)

        # 10 genuine high-effort games
        for i in range(1, 11):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 1000 + i,
                    "title": f"Handcrafted Chronicles {i}",
                    "developers": [f"Indie Studio {i}"],
                    "publishers": [f"Indie Studio {i}"],
                    "price_cents": 1999,
                    "release_date": "May 10, 2024",
                    "release_ts": 1_715_300_000 - i * 86400 * 30,
                    "short_description": f"A deeply tactical hand-drawn strategy RPG with unique mechanics #{i}.",
                    "about_the_game": "Built over 4 years with original art, custom soundtrack, modding tools, and full controller support. " * 6,
                    "genres": ["Strategy", "RPG", "Indie"],
                    "categories": ["Single-player", "Steam Cloud", "Full controller support", "Steam Achievements"],
                    "tags": ["Tactical", "Hand-drawn", "Deep Story", "Great Soundtrack", "Indie"],
                    "language_count": 8,
                    "has_demo": True,
                    "demo_count": 1,
                    "achievement_count": 45,
                    "movie_count": 2,
                    "screenshot_count": 10,
                    "website": f"https://studio{i}.example.com",
                    "support_url": f"https://studio{i}.example.com/support",
                    "metacritic_score": 82,
                    "ai_disclosed": False,
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 150 + i * 20,
                    "total_positive": 140 + i * 18,
                    "total_negative": 10 + i * 2,
                    "positive_ratio": 0.92,
                    "sampled_count": 50,
                    "pos_median_playtime_hrs": 18.5,
                    "neg_median_playtime_hrs": 3.2,
                    "pos_p90_playtime_hrs": 65.0,
                    "low_game_count_pos_ratio": 0.04,
                    "free_key_pos_ratio": 0.02,
                    "review_burstiness_48h": 0.12,
                    "slop_keyword_neg_ratio": 0.0,
                    "median_review_len": 320.0,
                },
            )
            upsert_curator_recommendation(conn, "cur1", iid, "recommended")

        # 10 low-effort slop factory games (same rapid-fire publisher, AI art, boilerplate, shallow playtime)
        for i in range(1, 11):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 2000 + i,
                    "title": f"Waifu Idle Clicker Simulator 2026: Part {i}",
                    "developers": ["SlopFactory LLC"],
                    "publishers": ["SlopFactory LLC"],
                    "price_cents": 199,
                    "release_date": "Nov 1, 2026",
                    "release_ts": 1_793_491_200 + i * 86400 * 2,
                    "short_description": "Embark on an unforgettable journey! Dive into a world of stunning visuals and endless possibilities.",
                    "about_the_game": "Are you ready to unleash your inner hero? Immerse yourself in captivating story!",
                    "genres": ["Casual"],
                    "categories": ["Single-player"],
                    "tags": ["Clicker"],
                    "language_count": 1,
                    "has_demo": False,
                    "achievement_count": 0,
                    "movie_count": 0,
                    "screenshot_count": 3,
                    "ai_disclosed": True,
                    "ai_disclosure_text": "All images, portraits, backgrounds, and voices were generated using AI tools.",
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 15,
                    "total_positive": 9,
                    "total_negative": 6,
                    "positive_ratio": 0.60,
                    "sampled_count": 15,
                    "pos_median_playtime_hrs": 0.2,
                    "neg_median_playtime_hrs": 0.15,
                    "pos_p90_playtime_hrs": 0.5,
                    "low_game_count_pos_ratio": 0.75,
                    "free_key_pos_ratio": 0.80,
                    "review_burstiness_48h": 0.90,
                    "slop_keyword_neg_ratio": 0.85,
                    "median_review_len": 22.0,
                },
            )

        # Extract features using fast offline backend (no network needed)
        n_feat = extract_all_features(conn, backend="fast", download_images=False)
        assert n_feat == 20

        # Label 14 of the 20 games (leave 6 completely unlabeled as holdout test!)
        for i in range(1, 8):
            set_earnestness_label(conn, f"steam:{1000 + i}", "earnest")
            set_earnestness_label(conn, f"steam:{2000 + i}", "reject", reject_reason="ai_clone")

        report = train_earnestness_models(conn, model_path=model_file)
        assert report["n_labeled"] == 14

        n_scored = score_all_items(conn, model_path=model_file)
        assert n_scored == 20

        # Verify unlabeled holdout games (1008..1010 vs 2008..2010) separate cleanly
        preds = {
            r["item_id"]: (r["p_earnest"], r["verdict"])
            for r in conn.execute("SELECT item_id, p_earnest, verdict FROM predictions").fetchall()
        }
        holdout_earnest = [preds[f"steam:{1000 + i}"] for i in (8, 9, 10)]
        holdout_reject = [preds[f"steam:{2000 + i}"] for i in (8, 9, 10)]
        assert min(p for p, _ in holdout_earnest) > 0.70
        assert max(p for p, _ in holdout_reject) < 0.35
        assert all(v == "PASS" for _, v in holdout_earnest)
        assert all(v == "FILTER" for _, v in holdout_reject)

    # Verify FastAPI labeling & browser endpoints
    client = TestClient(create_app(db_file))
    assert client.get("/").status_code == 200
    stats = client.get("/api/stats").json()
    assert stats["steam_games"] == 20
    assert stats["predictions"] == 20
    pair_resp = client.get("/api/next-pair")
    assert pair_resp.status_code == 200
    games_resp = client.get("/api/games?sort=lowest&limit=5")
    assert games_resp.status_code == 200
    assert len(games_resp.json()) == 5
