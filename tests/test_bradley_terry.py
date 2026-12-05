"""Tests for Bradley-Terry pairwise + anchor target calibration."""

from pathlib import Path

from steamsieve.db import add_pairwise_label, db_session, init_db, set_anchor_label, upsert_steam_game
from steamsieve.labeling.bradley_terry import compute_effort_targets, pick_next_pair


def test_bradley_terry_orders_items_and_calibrates_anchors(tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "bt.db")
    with db_session(db_file) as conn:
        for appid in (1, 2, 3, 4):
            upsert_steam_game(conn, {"appid": appid, "title": f"Game {appid}"})

        # Clear dominance: 1 > 2 > 3 > 4
        for _ in range(3):
            add_pairwise_label(conn, "steam:1", "steam:2", "a")
            add_pairwise_label(conn, "steam:2", "steam:3", "a")
            add_pairwise_label(conn, "steam:3", "steam:4", "a")
            add_pairwise_label(conn, "steam:1", "steam:4", "a")

        set_anchor_label(conn, "steam:1", "high")
        set_anchor_label(conn, "steam:4", "slop")

        targets = {t.item_id: t.score for t in compute_effort_targets(conn)}
        assert targets["steam:1"] > targets["steam:2"] > targets["steam:3"] > targets["steam:4"]
        assert targets["steam:1"] > 70.0
        assert targets["steam:4"] < 30.0

        pair = pick_next_pair(conn)
        assert pair is not None and pair[0] != pair[1]
