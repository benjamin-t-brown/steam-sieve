"""Tests for 3-button triage UI, active-learning queue, undo, retrain API, and CSV/JSONL label portability."""

from pathlib import Path

from fastapi.testclient import TestClient

from steamsieve.db import (
    db_session,
    init_db,
    set_earnestness_label,
    upsert_review_summary,
    upsert_steam_game,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.labeling.io import export_labels_to_file, import_labels_from_file
from steamsieve.labeling.reviews import (
    compute_human_ai_diff,
    export_ai_reviews_to_file,
    export_blind_review_packet,
    import_ai_reviews_from_file,
)
from steamsieve.labeling.web import create_app
from steamsieve.model.train import train_earnestness_models


def _seed_two_class_db(db_file: Path) -> None:
    with db_session(db_file) as conn:
        for i in range(1, 7):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 4000 + i,
                    "title": f"Earnest Quest {i}",
                    "developers": [f"GoodDev {i}"],
                    "publishers": [f"GoodDev {i}"],
                    "price_cents": 1999,
                    "release_ts": 1_720_000_000 + i * 86400,
                    "short_description": f"Handcrafted adventure RPG with original art and music #{i}.",
                    "about_the_game": "Original world, deep mechanics, controller support. " * 4,
                    "genres": ["RPG", "Indie"],
                    "categories": ["Single-player", "Steam Cloud"],
                    "tags": ["RPG", "Hand-drawn"],
                    "language_count": 6,
                    "has_demo": True,
                    "achievement_count": 30,
                    "movie_count": 2,
                    "screenshot_count": 8,
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 100,
                    "total_positive": 94,
                    "total_negative": 6,
                    "positive_ratio": 0.94,
                    "sampled_count": 40,
                    "pos_median_playtime_hrs": 14.0,
                    "neg_median_playtime_hrs": 2.5,
                    "pos_p90_playtime_hrs": 40.0,
                    "low_game_count_pos_ratio": 0.04,
                    "free_key_pos_ratio": 0.02,
                    "review_burstiness_48h": 0.10,
                    "slop_keyword_neg_ratio": 0.0,
                    "median_review_len": 240.0,
                },
            )
            if i <= 4:
                set_earnestness_label(conn, iid, "earnest", source="seed_csv", notes="seed earnest")

        for i in range(1, 7):
            iid = upsert_steam_game(
                conn,
                {
                    "appid": 5000 + i,
                    "title": f"Drop Clicker Clone {i}",
                    "developers": [f"SlopDev {i}"],
                    "publishers": [f"SlopDev {i}"],
                    "price_cents": 0,
                    "is_free": True,
                    "release_ts": 1_760_000_000 + i * 86400,
                    "short_description": "Click the egg endlessly! Unforgettable journey and stunning visuals!",
                    "about_the_game": "Click for drops!",
                    "genres": ["Casual"],
                    "categories": ["Single-player"],
                    "tags": ["Clicker"],
                    "language_count": 1,
                    "has_demo": False,
                    "achievement_count": 0,
                    "movie_count": 0,
                    "screenshot_count": 3,
                    "ai_disclosed": True,
                },
            )
            upsert_review_summary(
                conn,
                iid,
                {
                    "total_reviews": 20,
                    "total_positive": 11,
                    "total_negative": 9,
                    "positive_ratio": 0.55,
                    "sampled_count": 20,
                    "pos_median_playtime_hrs": 0.2,
                    "neg_median_playtime_hrs": 0.1,
                    "pos_p90_playtime_hrs": 0.5,
                    "low_game_count_pos_ratio": 0.75,
                    "free_key_pos_ratio": 0.70,
                    "review_burstiness_48h": 0.85,
                    "slop_keyword_neg_ratio": 0.80,
                    "median_review_len": 25.0,
                },
            )
            if i <= 4:
                set_earnestness_label(
                    conn, iid, "reject", reject_reason="idle_farm", source="seed_csv"
                )

        extract_all_features(conn, backend="fast", download_images=False)


def test_triage_active_queue_undo_and_retrain(tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "triage.db")
    model_file = tmp_path / "earnestness_model.joblib"
    _seed_two_class_db(db_file)

    # Seed explicit predictions on the 4 unlabeled games (4005, 4006, 5005, 5006)
    # so we can deterministically verify active-learning priority!
    with db_session(db_file) as conn:
        preds = [
            # Confident earnest (low uncertainty, zero disagreement)
            ("steam:4005", 0.95, 0.95, 0.95, "PASS"),
            # Highly uncertain + big full/cold disagreement -> SHOULD BE PICKED FIRST!
            ("steam:4006", 0.52, 0.82, 0.22, "REVIEW"),
            # Confident reject
            ("steam:5005", 0.08, 0.08, 0.08, "FILTER"),
            # Moderate disagreement
            ("steam:5006", 0.35, 0.55, 0.15, "REVIEW"),
        ]
        for iid, p, pf, pc, verdict in preds:
            conn.execute(
                """
                INSERT INTO predictions (
                    item_id, effort_score, cold_start_score,
                    p_earnest, p_earnest_full, p_earnest_cold, verdict,
                    confidence, model_version, reasons_json, scored_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0.7, 'test', '[]', '2026-12-05T00:00:00Z')
                """,
                (iid, p * 100.0, pc * 100.0, p, pf, pc, verdict),
            )

    client = TestClient(create_app(db_file, model_path=model_file))

    # Active queue should ONLY include uncertain / disagreement games (4006 and 5006, not confident 4005/5005)
    q1 = client.get("/api/next-item?mode=active").json()
    assert q1["game"]["item_id"] == "steam:4006"
    assert q1["remaining_unlabeled"] == 2
    assert q1["can_undo"] is False

    # Label steam:4006 with MULTIPLE reasons + needs_revisit=True
    lbl_res = client.post(
        "/api/label",
        json={
            "item_id": "steam:4006",
            "label": "reject",
            "reject_reasons": ["low_effort_derivation", "ai_clone"],
            "needs_revisit": True,
            "notes": "obvious AI derivative clone",
        },
    )
    assert lbl_res.status_code == 200
    assert lbl_res.json()["stats"]["earnestness_labels"] == 9
    assert lbl_res.json()["stats"]["revisit_count"] == 1
    assert lbl_res.json()["can_undo"] is True

    # Direct fetch and revisit queue confirm canonical multi-reason + needs_revisit storage
    fetched = client.get("/api/next-item?item_id=steam:4006").json()["game"]
    assert fetched["reject_reasons"] == ["ai_clone", "low_effort_derivation"]
    assert fetched["reject_reason"] == "ai_clone,low_effort_derivation"
    assert fetched["needs_revisit"] is True

    revisit_q = client.get("/api/next-item?mode=revisit").json()
    assert revisit_q["game"]["item_id"] == "steam:4006"
    assert revisit_q["remaining_unlabeled"] == 1
    revisit_browse = client.get("/api/games?label_filter=revisit").json()
    assert [g["item_id"] for g in revisit_browse] == ["steam:4006"]

    # Next item should now be steam:5006 (second highest uncertainty/disagreement)
    q2 = client.get("/api/next-item?mode=active").json()
    assert q2["game"]["item_id"] == "steam:5006"

    # Undo should restore steam:4006 back to unlabeled and return it
    undo_res = client.post("/api/undo")
    assert undo_res.status_code == 200
    assert undo_res.json()["undone_item_id"] == "steam:4006"
    assert undo_res.json()["game"]["earnest_label"] is None
    assert undo_res.json()["stats"]["earnestness_labels"] == 8

    # Overwrite an existing seed label, then undo -> should restore original seed label!
    assert (
        client.post(
            "/api/label",
            json={"item_id": "steam:4001", "label": "borderline", "notes": "testing undo"},
        ).status_code
        == 200
    )
    undo2 = client.post("/api/undo").json()
    assert undo2["game"]["item_id"] == "steam:4001"
    assert undo2["game"]["earnest_label"] == "earnest"
    assert undo2["game"]["label_source"] == "seed_csv"

    # Retrain & rescore directly via API
    retrain_res = client.post("/api/retrain")
    assert retrain_res.status_code == 200
    rdata = retrain_res.json()
    assert rdata["ok"] is True
    assert rdata["n_labeled"] == 8
    assert rdata["n_scored"] == 12
    assert model_file.exists()

    # Browse API filters by verdict / label_filter / sort=disagreement
    unlabeled = client.get("/api/games?label_filter=unlabeled&sort=disagreement").json()
    assert len(unlabeled) == 4


def test_label_export_and_import_csv_and_jsonl(tmp_path: Path) -> None:
    src_db = init_db(tmp_path / "src.db")
    dst_db = init_db(tmp_path / "dst.db")
    _seed_two_class_db(src_db)
    _seed_two_class_db(dst_db)

    # Add 2 manual web_ui labels in src_db (including multi-reason low_effort_derivation)
    with db_session(src_db) as conn:
        set_earnestness_label(conn, "steam:4005", "earnest", source="web_ui", notes="good indie")
        set_earnestness_label(
            conn,
            "steam:5005",
            "reject",
            reject_reason=["low_effort_derivation", "ai_clone"],
            needs_revisit=True,
            source="web_ui",
            notes="ai derivative slop",
        )

        csv_all = tmp_path / "all_labels.csv"
        jsonl_manual = tmp_path / "manual_labels.jsonl"
        assert export_labels_to_file(conn, csv_all, manual_only=False) == 10
        assert export_labels_to_file(conn, jsonl_manual, manual_only=True) == 2

    # Import manual JSONL into dst_db with overwrite=False
    with db_session(dst_db) as conn:
        stats = import_labels_from_file(conn, jsonl_manual, overwrite=False)
        assert stats["imported"] == 2
        assert stats["skipped_existing"] == 0
        assert stats["invalid"] == 0

        # Importing all_labels.csv with overwrite=False should skip all 10 existing labels
        stats2 = import_labels_from_file(conn, csv_all, overwrite=False)
        assert stats2["imported"] == 0
        assert stats2["skipped_existing"] == 10

        # Importing with overwrite=True re-applies all 10
        stats3 = import_labels_from_file(conn, csv_all, overwrite=True)
        assert stats3["imported"] == 10

        row = conn.execute(
            "SELECT label, reject_reason, needs_revisit, source, notes FROM earnestness_labels WHERE item_id = 'steam:5005'"
        ).fetchone()
        assert row["label"] == "reject"
        assert row["reject_reason"] == "ai_clone,low_effort_derivation"
        assert row["needs_revisit"] == 1
        assert row["source"] == "web_ui"
        assert row["notes"] == "ai derivative slop"


def test_independent_ai_review_blind_packet_and_human_ai_diff(tmp_path: Path) -> None:
    import json

    db_file = init_db(tmp_path / "dual_review.db")
    model_file = tmp_path / "model.joblib"
    _seed_two_class_db(db_file)

    packet_path = tmp_path / "blind_packet.json"
    with db_session(db_file) as conn:
        # Export strictly blind packet for all games
        count = export_blind_review_packet(conn, packet_path, scope="all", reviewer="gemini")
        assert count == 12

    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    assert packet["count"] == 12
    for g in packet["games"]:
        # Verify zero leakage of human labels or model scores
        for forbidden in ("label", "earnest_label", "reject_reason", "p_earnest", "effort_score"):
            assert forbidden not in g

    # Write independent AI reviews (overlapping 8 human-labeled + 2 unlabeled games)
    ai_jsonl = tmp_path / "ai_reviews.jsonl"
    ai_rows = [
        # Agree on 4001..4003 (earnest)
        {"appid": 4001, "label": "earnest", "confidence": 0.95, "rationale": "Original RPG"},
        {"appid": 4002, "label": "earnest", "confidence": 0.90, "rationale": "Clear craft"},
        {"appid": 4003, "label": "earnest", "confidence": 0.88, "rationale": "Sincere indie"},
        # AI stricter major flip on 4004 (Human=earnest, AI=reject)
        {
            "appid": 4004,
            "label": "reject",
            "reject_reasons": ["low_effort_derivation"],
            "confidence": 0.72,
            "rationale": "Looks derivative",
        },
        # Agree on 5001..5003 (reject)
        {"appid": 5001, "label": "reject", "reject_reasons": ["idle_farm"], "confidence": 0.96},
        {"appid": 5002, "label": "reject", "reject_reasons": ["idle_farm"], "confidence": 0.92},
        {"appid": 5003, "label": "reject", "reject_reasons": ["idle_farm"], "confidence": 0.91},
        # Human stricter soft disagreement on 5004 (Human=reject, AI=borderline)
        {"appid": 5004, "label": "borderline", "confidence": 0.55, "rationale": "Unclear"},
        # Unlabeled game 4005 reviewed by AI (must stay BLIND in UI until human labels it!)
        {"appid": 4005, "label": "earnest", "confidence": 0.91, "rationale": "Blind AI verdict"},
    ]
    ai_jsonl.write_text("\n".join(json.dumps(r) for r in ai_rows) + "\n", encoding="utf-8")

    with db_session(db_file) as conn:
        imp = import_ai_reviews_from_file(
            conn,
            ai_jsonl,
            default_reviewer="gemini",
            default_model_name="Gemini 4 Neon",
            default_reasoning_effort="high",
        )
        assert imp["imported"] == 9
        assert imp["invalid"] == 0

        # Confirm model training ONLY uses human earnestness_labels (still 8, NOT 9!)
        train_rep = train_earnestness_models(conn, model_path=model_file)
        assert train_rep["n_labeled"] == 8

        diff = compute_human_ai_diff(conn, reviewer="gemini")
        assert diff["model_name"] == "Gemini 4 Neon"
        assert diff["reasoning_effort"] == "high"
        assert diff["overlap_count"] == 8
        assert diff["ai_only_count"] == 1
        assert diff["human_only_count"] == 0
        assert diff["exact_agreement_count"] == 6
        assert diff["major_flip_count"] == 1
        assert diff["ai_stricter_count"] == 1
        assert diff["human_stricter_count"] == 1
        assert diff["cohen_kappa"] is not None
        assert diff["items"][0]["appid"] == 4004  # Major flip sorted first

        # Round-trip AI export
        ai_csv = tmp_path / "ai_export.csv"
        assert export_ai_reviews_to_file(conn, ai_csv, reviewer="gemini") == 9

    # Verify UI blindness on unlabeled game 4005 vs revealed on labeled game 4004
    client = TestClient(create_app(db_file, model_path=model_file))
    unlabeled_view = client.get("/api/next-item?item_id=steam:4005").json()["game"]
    assert unlabeled_view["ai_reviews"] == []  # Blind while human hasn't labeled!

    labeled_view = client.get("/api/next-item?item_id=steam:4004").json()["game"]
    assert len(labeled_view["ai_reviews"]) == 1
    assert labeled_view["ai_reviews"][0]["label"] == "reject"
    assert labeled_view["ai_reviews"][0]["reject_reasons"] == ["low_effort_derivation"]

    diff_api = client.get("/api/review-diff?reviewer=gemini&filter_mode=major").json()
    assert len(diff_api["filtered_items"]) == 1
    assert diff_api["filtered_items"][0]["appid"] == 4004

    # Verify /blind route & /api/blind/next-item strictly strip human labels & model scores
    assert client.get("/blind").status_code == 200
    blind_resp = client.get("/api/blind/next-item?reviewer=playwright-ai&scope=human_labeled").json()
    assert blind_resp["remaining"] == 8
    blind_game = blind_resp["game"]
    assert blind_game is not None
    for forbidden in (
        "earnest_label",
        "reject_reason",
        "reject_reasons",
        "p_earnest",
        "effort_score",
        "verdict",
        "reasons",
    ):
        assert forbidden not in blind_game

    # Submit via /api/ai-label -> writes to ai_reviews, never touches earnestness_labels
    ai_sub = client.post(
        "/api/ai-label",
        json={
            "item_id": blind_game["item_id"],
            "label": "reject",
            "reject_reasons": ["ai_clone", "low_effort_derivation"],
            "reviewer": "playwright-ai",
            "model_name": "Gemini 4 Neon",
            "reasoning_effort": "high",
            "confidence": 0.85,
            "rationale": "Checked Steam page and YouTube; obvious template clone.",
        },
    )
    assert ai_sub.status_code == 200
    assert ai_sub.json()["reviewer_total"] == 1
    assert ai_sub.json()["model_name"] == "Gemini 4 Neon"
    assert ai_sub.json()["reasoning_effort"] == "high"
    assert ai_sub.json()["reject_reasons"] == ["ai_clone", "low_effort_derivation"]

    # Remaining count for playwright-ai drops from 8 -> 7, human labels still 8
    blind_resp2 = client.get("/api/blind/next-item?reviewer=playwright-ai&scope=human_labeled").json()
    assert blind_resp2["remaining"] == 7
    assert client.get("/api/stats").json()["earnestness_labels"] == 8
