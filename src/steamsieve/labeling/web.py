"""Local FastAPI web app for fast side-by-side pairwise effort labeling and score browsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from steamsieve.config import DB_PATH
from steamsieve.db import (
    ANCHOR_TIER_SCORES,
    add_pairwise_label,
    db_session,
    get_db_stats,
    set_anchor_label,
)
from steamsieve.labeling.bradley_terry import pick_next_pair


class PairwiseVoteIn(BaseModel):
    item_a: str
    item_b: str
    winner: str  # 'a' | 'b' | 'tie'
    notes: str | None = None


class AnchorIn(BaseModel):
    item_id: str
    effort_tier: str  # 'high' | 'medium' | 'low' | 'slop'
    notes: str | None = None


def _serialize_game(row: Any) -> dict[str, Any]:
    def _jlist(val: str | None) -> list[Any]:
        if not val:
            return []
        try:
            return json.loads(val)
        except Exception:
            return []

    return {
        "item_id": row["item_id"],
        "appid": row["appid"],
        "title": row["title"],
        "developer": row["creator_name"],
        "publisher": row["publisher_name"],
        "release_date": row["release_date"],
        "price_usd": (
            0.0
            if row["is_free"]
            else (round(row["price_cents"] / 100.0, 2) if row["price_cents"] is not None else None)
        ),
        "is_free": bool(row["is_free"]),
        "early_access": bool(row["early_access"]),
        "short_description": row["short_description"] or "",
        "genres": _jlist(row["genres_json"]),
        "tags": _jlist(row["tags_json"])[:8],
        "header_image": row["header_image"],
        "screenshots": [
            s.get("thumbnail") or s.get("full")
            for s in _jlist(row["screenshots_json"])[:4]
            if isinstance(s, dict)
        ],
        "has_demo": bool(row["has_demo"]),
        "achievement_count": row["achievement_count"] or 0,
        "language_count": row["language_count"] or 0,
        "ai_disclosed": bool(row["ai_disclosed"]),
        "ai_disclosure_text": row["ai_disclosure_text"],
        "total_reviews": row["total_reviews"],
        "positive_ratio": row["positive_ratio"],
        "pos_median_playtime_hrs": row["pos_median_playtime_hrs"],
        "free_key_pos_ratio": row["free_key_pos_ratio"],
        "slop_keyword_neg_ratio": row["slop_keyword_neg_ratio"],
        "effort_score": row["effort_score"],
        "confidence": row["confidence"],
        "reasons": _jlist(row["reasons_json"]),
        "anchor_tier": row["anchor_tier"],
        "store_url": f"https://store.steampowered.com/app/{row['appid']}/",
    }


GAME_QUERY = """
SELECT
    i.item_id, i.title, i.creator_name, i.publisher_name, i.release_date,
    g.appid, g.is_free, g.price_cents, g.early_access, g.short_description,
    g.genres_json, g.tags_json, g.header_image, g.screenshots_json,
    g.has_demo, g.achievement_count, g.language_count,
    g.ai_disclosed, g.ai_disclosure_text,
    r.total_reviews, r.positive_ratio, r.pos_median_playtime_hrs,
    r.free_key_pos_ratio, r.slop_keyword_neg_ratio,
    p.effort_score, p.confidence, p.reasons_json,
    a.effort_tier AS anchor_tier
FROM items i
JOIN steam_games g ON g.item_id = i.item_id
LEFT JOIN steam_reviews_summary r ON r.item_id = i.item_id
LEFT JOIN predictions p ON p.item_id = i.item_id
LEFT JOIN anchor_labels a ON a.item_id = i.item_id
"""


def create_app(db_path: Path | None = None) -> FastAPI:
    target_db = db_path or DB_PATH
    app = FastAPI(title="SteamSieve Labeler & Explorer")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/api/stats")
    def api_stats() -> dict[str, int]:
        with db_session(target_db) as conn:
            return get_db_stats(conn)

    @app.get("/api/next-pair")
    def api_next_pair() -> dict[str, Any]:
        with db_session(target_db) as conn:
            pair = pick_next_pair(conn)
            if pair is None:
                raise HTTPException(status_code=404, detail="Need at least 2 games in the database.")
            row_a = conn.execute(GAME_QUERY + " WHERE i.item_id = ?", (pair[0],)).fetchone()
            row_b = conn.execute(GAME_QUERY + " WHERE i.item_id = ?", (pair[1],)).fetchone()
            return {"a": _serialize_game(row_a), "b": _serialize_game(row_b)}

    @app.post("/api/vote")
    def api_vote(vote: PairwiseVoteIn) -> dict[str, Any]:
        if vote.winner not in {"a", "b", "tie"}:
            raise HTTPException(status_code=400, detail="winner must be 'a', 'b', or 'tie'")
        with db_session(target_db) as conn:
            label_id = add_pairwise_label(
                conn, vote.item_a, vote.item_b, vote.winner, notes=vote.notes
            )
            stats = get_db_stats(conn)
            return {"ok": True, "label_id": label_id, "stats": stats}

    @app.post("/api/anchor")
    def api_anchor(anchor: AnchorIn) -> dict[str, Any]:
        if anchor.effort_tier not in ANCHOR_TIER_SCORES:
            raise HTTPException(status_code=400, detail="Invalid effort_tier")
        with db_session(target_db) as conn:
            set_anchor_label(conn, anchor.item_id, anchor.effort_tier, notes=anchor.notes)
            return {"ok": True, "stats": get_db_stats(conn)}

    @app.get("/api/games")
    def api_games(
        sort: str = Query("lowest", pattern="^(lowest|highest|recent)$"),
        q: str = Query(""),
        ai_only: bool = Query(False),
        limit: int = Query(50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        where = ["i.platform = 'steam'"]
        params: list[Any] = []
        if q.strip():
            where.append("(i.title LIKE ? OR i.publisher_name LIKE ? OR i.creator_name LIKE ?)")
            like = f"%{q.strip()}%"
            params.extend([like, like, like])
        if ai_only:
            where.append("g.ai_disclosed = 1")

        if sort == "lowest":
            order = "CASE WHEN p.effort_score IS NULL THEN 1 ELSE 0 END, p.effort_score ASC, i.release_ts DESC"
        elif sort == "highest":
            order = "CASE WHEN p.effort_score IS NULL THEN 1 ELSE 0 END, p.effort_score DESC, i.release_ts DESC"
        else:
            order = "i.release_ts DESC"

        sql = f"{GAME_QUERY} WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?"
        params.append(limit)
        with db_session(target_db) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_serialize_game(r) for r in rows]

    return app


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SteamSieve — Effort Labeler & Explorer</title>
<style>
  :root {
    --bg: #0f141c; --card: #18212e; --border: #2a374b; --text: #e6edf3;
    --muted: #8b9bb4; --accent: #58a6ff; --good: #3fb950; --warn: #d29922; --bad: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 12px 24px; background: #141b26; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  .tabs { display: flex; gap: 8px; }
  .tab { background: transparent; border: 1px solid var(--border); color: var(--muted); padding: 6px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #08101a; border-color: var(--accent); }
  .stats { font-size: 13px; color: var(--muted); }
  main { max-width: 1400px; margin: 0 auto; padding: 18px 24px; }
  .prompt { text-align: center; margin-bottom: 14px; color: var(--muted); font-size: 14px; }
  .prompt strong { color: var(--text); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }
  .header-img { width: 100%; aspect-ratio: 460 / 215; object-fit: cover; background: #0b0f16; }
  .body { padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; flex: 1; }
  .title-row { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .title-row a { color: var(--text); text-decoration: none; font-size: 18px; font-weight: 700; }
  .title-row a:hover { color: var(--accent); text-decoration: underline; }
  .meta { font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 10px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; }
  .badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #223044; color: #c5d4e8; }
  .badge.ai { background: rgba(248,81,73,0.18); color: #ff8b85; border: 1px solid rgba(248,81,73,0.4); }
  .badge.demo { background: rgba(63,185,80,0.18); color: #7ee787; }
  .badge.score { background: rgba(88,166,255,0.2); color: #8ec5ff; font-weight: 700; }
  .desc { font-size: 13px; line-height: 1.45; color: #c9d5e3; }
  .ai-box { font-size: 12px; padding: 8px 10px; border-radius: 6px; background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.3); color: #ffb3ae; }
  .shots { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .shots img { width: 100%; aspect-ratio: 16/9; object-fit: cover; border-radius: 4px; cursor: pointer; border: 1px solid var(--border); }
  .forensics { font-size: 12px; color: var(--muted); display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; padding-top: 6px; border-top: 1px solid var(--border); }
  .forensics div strong { color: var(--text); display: block; font-size: 13px; }
  .anchor-row { display: flex; gap: 6px; align-items: center; padding-top: 8px; border-top: 1px solid var(--border); }
  .anchor-row span { font-size: 12px; color: var(--muted); margin-right: 4px; }
  .anchor-btn { font-size: 11px; padding: 4px 8px; border-radius: 5px; border: 1px solid var(--border); background: #131b26; color: var(--text); cursor: pointer; }
  .anchor-btn:hover { border-color: var(--accent); }
  .anchor-btn.selected { background: var(--accent); color: #08101a; border-color: var(--accent); font-weight: 700; }
  .ext-links { display: flex; flex-wrap: wrap; gap: 6px; }
  .ext-link { font-size: 11px; padding: 3px 8px; border-radius: 5px; border: 1px solid var(--border); background: #131b26; color: #9ecbff; text-decoration: none; font-weight: 600; }
  .ext-link:hover { border-color: var(--accent); color: #fff; }
  .ext-link.yt { color: #ff8b85; }
  .actions { display: flex; justify-content: center; gap: 12px; margin-top: 18px; flex-wrap: wrap; }
  .btn { padding: 11px 22px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); color: var(--text); font-size: 14px; font-weight: 700; cursor: pointer; }
  .btn.primary { background: var(--accent); color: #07111e; border-color: var(--accent); }
  .btn:hover { filter: brightness(1.1); }
  .kbd { font-size: 11px; opacity: 0.75; margin-left: 6px; padding: 1px 5px; border-radius: 4px; background: rgba(0,0,0,0.25); }
  .toolbar { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; align-items: center; }
  .toolbar input, .toolbar select { padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--text); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .score-pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-weight: 700; min-width: 44px; text-align: center; }
  .score-low { background: rgba(248,81,73,0.2); color: #ff8b85; }
  .score-mid { background: rgba(210,153,34,0.2); color: #f0c05a; }
  .score-high { background: rgba(63,185,80,0.2); color: #7ee787; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>SteamSieve</h1>
  <div class="tabs">
    <button class="tab active" id="tab-label" onclick="switchTab('label')">Pairwise Labeler</button>
    <button class="tab" id="tab-browse" onclick="switchTab('browse')">Browse & Scores</button>
  </div>
  <div class="stats" id="stats">Loading...</div>
</header>

<main>
  <section id="view-label">
    <div class="prompt">
      Which game shows <strong>more genuine craft &amp; effort</strong> (ignoring raw popularity)?
      Use keys: <strong>A</strong> (Left), <strong>D</strong> (Right), <strong>T</strong> (Tie), <strong>S</strong> (Skip).
    </div>
    <div class="grid" id="pair-grid"></div>
    <div class="actions">
      <button class="btn primary" onclick="vote('a')">Left Has More Effort <span class="kbd">A</span></button>
      <button class="btn" onclick="vote('tie')">Roughly Equal / Tie <span class="kbd">T</span></button>
      <button class="btn primary" onclick="vote('b')">Right Has More Effort <span class="kbd">D</span></button>
      <button class="btn" onclick="loadPair()">Skip <span class="kbd">S</span></button>
    </div>
  </section>

  <section id="view-browse" class="hidden">
    <div class="toolbar">
      <input type="text" id="q" placeholder="Filter by title, developer, publisher..." oninput="loadGames()" />
      <select id="sort" onchange="loadGames()">
        <option value="lowest">Lowest Effort Score First (Slop)</option>
        <option value="highest">Highest Effort Score First</option>
        <option value="recent">Most Recently Released</option>
      </select>
      <label style="font-size:13px; color:var(--muted);">
        <input type="checkbox" id="ai_only" onchange="loadGames()" /> AI-disclosed only
      </label>
    </div>
    <table>
      <thead>
        <tr><th>Score</th><th>Game</th><th>Publisher / Dev</th><th>Signals</th><th>Top Reasons</th></tr>
      </thead>
      <tbody id="games-body"></tbody>
    </table>
  </section>
</main>

<script>
let currentPair = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtPct(v) { return v == null ? '—' : Math.round(v * 100) + '%'; }
function fmtHrs(v) { return v == null ? '—' : v.toFixed(1) + 'h'; }

async function refreshStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  document.getElementById('stats').textContent =
    `Games: ${s.steam_games} · Pairwise Votes: ${s.pairwise_labels} · Anchors: ${s.anchor_labels} · Scored: ${s.predictions}`;
}

function renderCard(g, side) {
  const price = g.is_free ? 'Free' : (g.price_usd != null ? '$' + g.price_usd.toFixed(2) : 'N/A');
  const shots = (g.screenshots || []).map(u => `<a href="${esc(u)}" target="_blank"><img src="${esc(u)}" loading="lazy" /></a>`).join('');
  const tags = (g.tags || []).map(t => `<span class="badge">${esc(t)}</span>`).join('');
  const tiers = ['high', 'medium', 'low', 'slop'].map(t =>
    `<button class="anchor-btn ${g.anchor_tier === t ? 'selected' : ''}" onclick="setAnchor('${esc(g.item_id)}', '${t}', this)">${t}</button>`
  ).join('');
  const ytUrl = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(g.title + ' gameplay');
  const googleUrl = 'https://www.google.com/search?q=' + encodeURIComponent(g.title + ' steam game');
  const steamdbUrl = 'https://steamdb.info/app/' + encodeURIComponent(g.appid) + '/';
  return `
  <div class="card">
    ${g.header_image ? `<img class="header-img" src="${esc(g.header_image)}" />` : ''}
    <div class="body">
      <div class="title-row">
        <a href="${esc(g.store_url)}" target="_blank">${esc(g.title)}</a>
        <span style="color:var(--muted);font-size:13px;">${esc(price)}</span>
      </div>
      <div class="ext-links">
        <a class="ext-link yt" href="${esc(ytUrl)}" target="_blank" rel="noopener">YouTube Search</a>
        <a class="ext-link" href="${esc(googleUrl)}" target="_blank" rel="noopener">Google Search</a>
        <a class="ext-link" href="${esc(g.store_url)}" target="_blank" rel="noopener">Steam Page</a>
        <a class="ext-link" href="${esc(steamdbUrl)}" target="_blank" rel="noopener">SteamDB</a>
      </div>
      <div class="meta">
        <span>Dev: <strong>${esc(g.developer || 'Unknown')}</strong></span>
        <span>Pub: <strong>${esc(g.publisher || 'Unknown')}</strong></span>
        <span>Rel: ${esc(g.release_date || 'Unknown')}</span>
      </div>
      <div class="badges">
        ${g.effort_score != null ? `<span class="badge score">Model: ${g.effort_score.toFixed(0)}/100</span>` : ''}
        ${g.ai_disclosed ? `<span class="badge ai">AI Disclosed</span>` : ''}
        ${g.has_demo ? `<span class="badge demo">Has Demo</span>` : ''}
        ${g.early_access ? `<span class="badge">Early Access</span>` : ''}
        ${tags}
      </div>
      ${g.ai_disclosed && g.ai_disclosure_text ? `<div class="ai-box"><strong>AI Disclosure:</strong> ${esc(g.ai_disclosure_text.slice(0, 260))}</div>` : ''}
      <div class="desc">${esc(g.short_description)}</div>
      <div class="shots">${shots}</div>
      <div class="forensics">
        <div>Reviews<strong>${g.total_reviews ?? '—'} (${fmtPct(g.positive_ratio)})</strong></div>
        <div>Pos. Med. Playtime<strong>${fmtHrs(g.pos_median_playtime_hrs)}</strong></div>
        <div>Free/Key Pos %<strong>${fmtPct(g.free_key_pos_ratio)}</strong></div>
      </div>
      <div class="anchor-row">
        <span>Anchor tag:</span>${tiers}
      </div>
    </div>
  </div>`;
}

async function loadPair() {
  const res = await fetch('/api/next-pair');
  if (!res.ok) {
    document.getElementById('pair-grid').innerHTML = '<p style="color:var(--muted)">Ingest at least 2 games first using <code>steamsieve ingest-recent</code>.</p>';
    return;
  }
  currentPair = await res.json();
  document.getElementById('pair-grid').innerHTML =
    renderCard(currentPair.a, 'a') + renderCard(currentPair.b, 'b');
  refreshStats();
}

async function vote(winner) {
  if (!currentPair) return;
  await fetch('/api/vote', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({item_a: currentPair.a.item_id, item_b: currentPair.b.item_id, winner})
  });
  await loadPair();
}

async function setAnchor(itemId, tier, btn) {
  await fetch('/api/anchor', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({item_id: itemId, effort_tier: tier})
  });
  btn.parentElement.querySelectorAll('.anchor-btn').forEach(b => b.classList.remove('selected'));
  btn.classList.add('selected');
  refreshStats();
}

function scoreClass(v) {
  if (v == null) return '';
  if (v < 35) return 'score-low';
  if (v < 65) return 'score-mid';
  return 'score-high';
}

async function loadGames() {
  const q = encodeURIComponent(document.getElementById('q').value);
  const sort = document.getElementById('sort').value;
  const aiOnly = document.getElementById('ai_only').checked;
  const res = await fetch(`/api/games?sort=${sort}&q=${q}&ai_only=${aiOnly}&limit=100`);
  const games = await res.json();
  document.getElementById('games-body').innerHTML = games.map(g => {
    const ytUrl = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(g.title + ' gameplay');
    const googleUrl = 'https://www.google.com/search?q=' + encodeURIComponent(g.title + ' steam game');
    return `
    <tr>
      <td><span class="score-pill ${scoreClass(g.effort_score)}">${g.effort_score != null ? g.effort_score.toFixed(0) : '—'}</span></td>
      <td>
        <a href="${esc(g.store_url)}" target="_blank" style="color:var(--text);font-weight:600;text-decoration:none;">${esc(g.title)}</a><br>
        <span style="color:var(--muted);font-size:12px;">${esc(g.release_date || '')}</span>
        <div class="ext-links" style="margin-top:4px;">
          <a class="ext-link yt" href="${esc(ytUrl)}" target="_blank" rel="noopener">YouTube</a>
          <a class="ext-link" href="${esc(googleUrl)}" target="_blank" rel="noopener">Google</a>
        </div>
      </td>
      <td>${esc(g.publisher || '')}<br><span style="color:var(--muted);font-size:12px;">${esc(g.developer || '')}</span></td>
      <td>${g.ai_disclosed ? '<span class="badge ai">AI</span> ' : ''}${g.total_reviews ?? 0} rev · ${fmtHrs(g.pos_median_playtime_hrs)}</td>
      <td style="font-size:12px;color:#b8c7d9;">${(g.reasons || []).slice(0, 3).map(r => esc(r)).join('<br>')}</td>
    </tr>`;
  }).join('');
}

function switchTab(tab) {
  document.getElementById('tab-label').classList.toggle('active', tab === 'label');
  document.getElementById('tab-browse').classList.toggle('active', tab === 'browse');
  document.getElementById('view-label').classList.toggle('hidden', tab !== 'label');
  document.getElementById('view-browse').classList.toggle('hidden', tab !== 'browse');
  if (tab === 'browse') loadGames();
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (document.getElementById('view-label').classList.contains('hidden')) return;
  if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') vote('a');
  else if (e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') vote('b');
  else if (e.key === 't' || e.key === 'T') vote('tie');
  else if (e.key === 's' || e.key === 'S') loadPair();
});

loadPair();
</script>
</body>
</html>
"""
