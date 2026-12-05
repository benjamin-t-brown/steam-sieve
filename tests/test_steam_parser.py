"""Tests for Steam HTML parsing and review forensics."""

from steamsieve.sources.steam import (
    compute_review_forensics,
    count_supported_languages,
    parse_steam_release_ts,
    parse_store_html,
)


def test_parse_store_html_extracts_ai_disclosure_and_tags() -> None:
    html = """
    <html><body>
      <div class="early_access_header">Early Access Game</div>
      <div class="glance_tags">
        <a class="app_tag">Roguelike</a>
        <a class="app_tag">Indie</a>
        <a class="app_tag">+</a>
      </div>
      <div id="ai_content_description">
        The developers describe how their game uses AI Generated Content like this:
        We used generative AI for character portraits and background art.
      </div>
    </body></html>
    """
    parsed = parse_store_html(html)
    assert parsed["early_access"] is True
    assert parsed["tags"] == ["Roguelike", "Indie"]
    assert parsed["ai_disclosed"] is True
    assert "character portraits" in (parsed["ai_disclosure_text"] or "")

    # Also verify Steam's heading + paragraph disclosure layout
    html2 = """
    <div class="game_page_autocollapse">
      <div id="game_area_content_descriptors" class="game_area_description">
        <h2>AI Generated Content Disclosure</h2>
        <p>The developers describe how their game uses AI Generated Content like this:</p>
        <p><i>Generative AI tools were used for Steam capsule artwork and textures.</i></p>
      </div>
    </div>
    """
    parsed2 = parse_store_html(html2)
    assert parsed2["ai_disclosed"] is True
    assert "Steam capsule artwork" in (parsed2["ai_disclosure_text"] or "")


def test_parse_steam_release_ts_and_languages() -> None:
    ts = parse_steam_release_ts("Oct 12, 2025")
    assert ts is not None and ts > 1_700_000_000
    assert parse_steam_release_ts("Coming soon") is None
    assert count_supported_languages("English<strong>*</strong>, French, German<br><strong>*</strong>full audio") == 3


def test_compute_review_forensics() -> None:
    payload = {
        "query_summary": {
            "total_reviews": 10,
            "total_positive": 6,
            "total_negative": 4,
            "review_score_desc": "Mixed",
        },
        "reviews": [
            {
                "voted_up": True,
                "review": "Great!",
                "timestamp_created": 1_700_000_000,
                "steam_purchase": False,
                "received_for_free": True,
                "author": {"playtime_forever": 12, "num_games_owned": 2},
            },
            {
                "voted_up": True,
                "review": "Nice game",
                "timestamp_created": 1_700_000_500,
                "steam_purchase": True,
                "received_for_free": False,
                "author": {"playtime_forever": 24, "num_games_owned": 3},
            },
            {
                "voted_up": False,
                "review": "Total asset flip and AI slop, refunded immediately.",
                "timestamp_created": 1_700_001_000,
                "steam_purchase": True,
                "received_for_free": False,
                "author": {"playtime_forever": 18, "num_games_owned": 150},
            },
            {
                "voted_up": False,
                "review": "Lazy template flip and cash grab.",
                "timestamp_created": 1_700_002_000,
                "steam_purchase": True,
                "received_for_free": False,
                "author": {"playtime_forever": 15, "num_games_owned": 80},
            },
            {
                "voted_up": True,
                "review": "ok",
                "timestamp_created": 1_700_003_000,
                "steam_purchase": False,
                "received_for_free": False,
                "author": {"playtime_forever": 6, "num_games_owned": 1},
            },
        ],
    }
    f = compute_review_forensics(payload)
    assert f["total_reviews"] == 10
    assert abs(f["positive_ratio"] - 0.6) < 1e-6
    assert abs(f["pos_median_playtime_hrs"] - 0.2) < 1e-6
    assert abs(f["low_game_count_pos_ratio"] - 1.0) < 1e-6
    assert abs(f["free_key_pos_ratio"] - (2 / 3)) < 1e-6
    assert abs(f["slop_keyword_neg_ratio"] - 1.0) < 1e-6
    assert abs(f["review_burstiness_48h"] - 1.0) < 1e-6
