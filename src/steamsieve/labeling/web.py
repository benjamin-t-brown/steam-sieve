"""Local FastAPI web app for fast 3-button earnestness triage, active learning, and score browsing."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from steamsieve.config import DB_PATH
from steamsieve.db import (
    ANCHOR_TIER_SCORES,
    EARNESTNESS_LABELS,
    VERDICTS,
    add_pairwise_label,
    db_session,
    delete_earnestness_label,
    format_reject_reasons,
    get_db_stats,
    parse_reject_reasons,
    set_ai_review,
    set_anchor_label,
    set_earnestness_label,
)
from steamsieve.labeling.bradley_terry import pick_next_pair
from steamsieve.labeling.reviews import compute_human_ai_diff
from steamsieve.model.score import score_all_items
from steamsieve.model.train import DEFAULT_MODEL_PATH, train_earnestness_models


class EarnestnessLabelIn(BaseModel):
    item_id: str
    label: str  # 'earnest' | 'borderline' | 'reject'
    reject_reason: str | None = None
    reject_reasons: list[str] | None = None
    needs_revisit: bool = False
    notes: str | None = None


class AiReviewIn(BaseModel):
    item_id: str
    label: str  # 'earnest' | 'borderline' | 'reject'
    reject_reason: str | None = None
    reject_reasons: list[str] | None = None
    reviewer: str = "ai-browser"
    model_name: str | None = None
    reasoning_effort: str | None = None
    confidence: float | None = None
    rationale: str | None = None


class PairwiseVoteIn(BaseModel):
    item_a: str
    item_b: str
    winner: str  # 'a' | 'b' | 'tie'
    notes: str | None = None


class AnchorIn(BaseModel):
    item_id: str
    effort_tier: str  # 'high' | 'medium' | 'low' | 'slop'
    notes: str | None = None


def _fetch_ai_reviews_for_item(conn: Any, item_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT reviewer, model_name, reasoning_effort, label, reject_reason, confidence, rationale, created_at
        FROM ai_reviews
        WHERE item_id = ?
        ORDER BY created_at DESC, reviewer ASC
        """,
        (item_id,),
    ).fetchall()
    return [
        {
            "reviewer": r["reviewer"],
            "model_name": r["model_name"],
            "reasoning_effort": r["reasoning_effort"],
            "label": r["label"],
            "reject_reason": r["reject_reason"],
            "reject_reasons": parse_reject_reasons(r["reject_reason"], strict=False),
            "confidence": r["confidence"],
            "rationale": r["rationale"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def _serialize_game(row: Any, ai_reviews: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    def _jlist(val: str | None) -> list[Any]:
        if not val:
            return []
        try:
            return json.loads(val)
        except Exception:
            return []

    p_earnest = row["p_earnest"]
    if p_earnest is None and row["effort_score"] is not None:
        p_earnest = float(row["effort_score"]) / 100.0
    p_cold = row["p_earnest_cold"]
    if p_cold is None and row["cold_start_score"] is not None:
        p_cold = float(row["cold_start_score"]) / 100.0
    p_full = row["p_earnest_full"] if row["p_earnest_full"] is not None else p_earnest

    disagreement = (
        abs(float(p_full) - float(p_cold))
        if (p_full is not None and p_cold is not None)
        else None
    )

    return {
        "item_id": row["item_id"],
        "appid": row["appid"],
        "title": row["title"],
        "developer": row["creator_name"],
        "publisher": row["publisher_name"],
        "release_date": row["release_date"],
        "release_ts": row["release_ts"],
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
        "p_earnest": p_earnest,
        "p_earnest_full": p_full,
        "p_earnest_cold": p_cold,
        "disagreement": disagreement,
        "verdict": row["verdict"],
        "confidence": row["confidence"],
        "reasons": _jlist(row["reasons_json"]),
        "earnest_label": row["earnest_label"],
        "reject_reason": row["reject_reason"],
        "reject_reasons": parse_reject_reasons(row["reject_reason"], strict=False),
        "needs_revisit": bool(row["needs_revisit"]) if row["needs_revisit"] is not None else False,
        "label_source": row["label_source"],
        "label_notes": row["label_notes"],
        "anchor_tier": row["anchor_tier"],
        "ai_reviews": ai_reviews if (ai_reviews is not None and row["earnest_label"]) else [],
        "store_url": f"https://store.steampowered.com/app/{row['appid']}/",
    }


def _serialize_blind_game(row: Any) -> dict[str, Any]:
    """Serialize a game for strictly blind AI review: ZERO human labels and ZERO model scores."""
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
        "tags": _jlist(row["tags_json"])[:10],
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
        "store_url": f"https://store.steampowered.com/app/{row['appid']}/",
    }


GAME_QUERY = """
SELECT
    i.item_id, i.title, i.creator_name, i.publisher_name, i.release_date, i.release_ts,
    g.appid, g.is_free, g.price_cents, g.early_access, g.short_description,
    g.genres_json, g.tags_json, g.header_image, g.screenshots_json,
    g.has_demo, g.achievement_count, g.language_count,
    g.ai_disclosed, g.ai_disclosure_text,
    r.total_reviews, r.positive_ratio, r.pos_median_playtime_hrs,
    r.free_key_pos_ratio, r.slop_keyword_neg_ratio,
    p.effort_score, p.cold_start_score,
    p.p_earnest, p.p_earnest_full, p.p_earnest_cold, p.verdict,
    p.confidence, p.reasons_json,
    e.label AS earnest_label, e.reject_reason, e.needs_revisit, e.source AS label_source, e.notes AS label_notes,
    a.effort_tier AS anchor_tier
FROM items i
JOIN steam_games g ON g.item_id = i.item_id
LEFT JOIN steam_reviews_summary r ON r.item_id = i.item_id
LEFT JOIN predictions p ON p.item_id = i.item_id
LEFT JOIN earnestness_labels e ON e.item_id = i.item_id
LEFT JOIN anchor_labels a ON a.item_id = i.item_id
"""


def _extended_stats(conn: Any) -> dict[str, Any]:
    stats: dict[str, Any] = dict(get_db_stats(conn))
    counts = {
        r["label"]: int(r["cnt"])
        for r in conn.execute(
            "SELECT label, COUNT(*) AS cnt FROM earnestness_labels GROUP BY label"
        ).fetchall()
    }
    stats["earnest_count"] = counts.get("earnest", 0)
    stats["borderline_count"] = counts.get("borderline", 0)
    stats["reject_count"] = counts.get("reject", 0)
    stats["revisit_count"] = int(
        conn.execute(
            "SELECT COUNT(*) FROM earnestness_labels WHERE needs_revisit = 1"
        ).fetchone()[0]
    )
    stats["unlabeled_count"] = max(
        0, int(stats.get("steam_games", 0)) - int(stats.get("earnestness_labels", 0))
    )
    return stats


def pick_next_triage_item(
    conn: Any,
    mode: str = "active",
    exclude_ids: set[str] | None = None,
    release_date: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, int]:
    """Select the next highest-value game for 3-button triage using active learning."""
    excluded = exclude_ids or set()

    where_clauses = ["i.platform = 'steam'"]
    params: list[Any] = []
    if mode == "revisit":
        where_clauses.append("e.needs_revisit = 1")
    elif mode != "all_disagreement":
        where_clauses.append("e.item_id IS NULL")

    if release_date and release_date.strip():
        from datetime import datetime, timezone

        try:
            dt = datetime.strptime(release_date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            day_start = int(dt.timestamp())
            where_clauses.append("i.release_ts >= ? AND i.release_ts < ?")
            params.extend([day_start, day_start + 86400])
        except ValueError:
            where_clauses.append("i.release_date LIKE ?")
            params.append(f"%{release_date.strip()}%")

    rows = conn.execute(f"{GAME_QUERY} WHERE {' AND '.join(where_clauses)}", params).fetchall()

    def _p_vals(r: Any) -> tuple[float | None, float | None, float | None]:
        p = r["p_earnest"]
        if p is None and r["effort_score"] is not None:
            p = float(r["effort_score"]) / 100.0
        pf = r["p_earnest_full"] if r["p_earnest_full"] is not None else p
        pc = r["p_earnest_cold"]
        if pc is None and r["cold_start_score"] is not None:
            pc = float(r["cold_start_score"]) / 100.0
        return (
            float(p) if p is not None else None,
            float(pf) if pf is not None else None,
            float(pc) if pc is not None else None,
        )

    def _in_queue_scope(r: Any) -> bool:
        p, pf, pc = _p_vals(r)
        disagreement = abs(pf - pc) if (pf is not None and pc is not None) else 0.0
        if mode == "review":
            return p is not None and (r["verdict"] == "REVIEW" or (0.35 <= p < 0.70))
        if mode == "disagreement":
            return disagreement >= 0.20
        if mode == "active":
            # Only queue high-leverage items: unscored, REVIEW zone, or notable full/cold disagreement
            if p is None:
                return True
            if r["verdict"] == "REVIEW" or (0.35 <= p < 0.70):
                return True
            return disagreement >= 0.20
        if mode == "backtest":
            return p is not None and r["verdict"] in ("PASS", "REVIEW", "FILTER")
        return True

    scoped_rows = [r for r in rows if _in_queue_scope(r)]

    if mode == "backtest":
        # Build a balanced ~24-game audit queue (up to 8 highest-signal games from each bucket)
        # interleaved PASS -> FILTER -> REVIEW so every 3 games tests all 3 failure modes.
        import math

        pass_rows: list[tuple[float, Any, str]] = []
        filter_rows: list[tuple[float, Any, str]] = []
        review_rows: list[tuple[float, Any, str]] = []

        for r in scoped_rows:
            p, pf, pc = _p_vals(r)
            assert p is not None
            disagreement = abs(pf - pc) if (pf is not None and pc is not None) else 0.0
            revs = float(r["total_reviews"] or 0)
            pos = float(r["positive_ratio"] or 0.0)
            ai = 1.0 if r["ai_disclosed"] else 0.0
            v = r["verdict"]

            if v == "PASS":
                # Risk of false PASS: AI-disclosed, near 70% boundary, low reviews, or cold disagreement
                low_rev_bonus = 0.35 if revs < 5 else 0.0
                score = (1.0 - p) * 1.4 + 0.55 * ai + low_rev_bonus + 0.8 * disagreement
                tag = f"Backtest PASS check ({p * 100:.0f}%{' · AI' if ai else ''}, {int(revs)} rev)"
                pass_rows.append((score, r, tag))
            elif v == "FILTER":
                # Risk of false HIDE: has positive reviews or sits near 35% boundary
                rev_signal = math.log1p(revs) * (0.45 + 0.55 * pos)
                score = rev_signal + p * 2.0 + 0.8 * disagreement
                tag = f"Backtest FILTER check ({p * 100:.0f}%, {int(revs)} rev)"
                filter_rows.append((score, r, tag))
            else:
                uncertainty = 1.0 - abs(p - 0.5) * 2.0
                score = uncertainty + 0.9 * disagreement + 0.2 * math.log1p(revs)
                tag = f"Backtest REVIEW check ({p * 100:.0f}%, Cold {(pc or p) * 100:.0f}%)"
                review_rows.append((score, r, tag))

        pass_rows.sort(key=lambda x: x[0], reverse=True)
        filter_rows.sort(key=lambda x: x[0], reverse=True)
        review_rows.sort(key=lambda x: x[0], reverse=True)

        cap = 8
        buckets = [pass_rows[:cap], filter_rows[:cap], review_rows[:cap]]
        interleaved: list[tuple[Any, str]] = []
        for idx in range(cap):
            for b in buckets:
                if idx < len(b):
                    interleaved.append((b[idx][1], b[idx][2]))

        remaining_total = len(interleaved)
        excluded = exclude_ids or set()
        for row_item, tag in interleaved:
            if row_item["item_id"] not in excluded:
                return _serialize_game(row_item), tag, remaining_total
        return None, None, remaining_total

    remaining_total = len(scoped_rows)
    excluded = exclude_ids or set()
    candidates = [r for r in scoped_rows if r["item_id"] not in excluded]
    if not candidates:
        return None, None, remaining_total

    def _score_candidate(r: Any) -> tuple[float, str]:
        p, pf, pc = _p_vals(r)
        rel_ts = float(r["release_ts"] or 0) / 1e12  # tiny recency tie-breaker

        if mode == "revisit":
            return (float(r["release_ts"] or 0), "Flagged to revisit")

        if mode == "recent":
            return (float(r["release_ts"] or 0), "Newest unlabeled release")

        if mode in {"disagreement", "all_disagreement"}:
            if pf is not None and pc is not None:
                diff = abs(pf - pc)
                return (
                    diff + rel_ts,
                    f"Full/Cold disagreement ({pf * 100:.0f}% vs {pc * 100:.0f}%)",
                )
            return (-1.0 + rel_ts, "Unscored release")

        if mode == "review":
            if p is not None:
                in_review = 1.0 if r["verdict"] == "REVIEW" else 0.0
                uncertainty = 1.0 - abs(p - 0.5) * 2.0
                return (
                    in_review + uncertainty + rel_ts,
                    f"Review zone (P={p * 100:.0f}%)"
                    if in_review
                    else f"Uncertain (P={p * 100:.0f}%)",
                )
            return (0.5 + rel_ts, "Unscored release")

        # Default: 'active' — blend uncertainty near 50% + |full - cold| disagreement
        if p is None:
            return (0.55 + rel_ts, "Unscored recent release")
        uncertainty = 1.0 - abs(p - 0.5) * 2.0
        disagreement = abs(pf - pc) if (pf is not None and pc is not None) else 0.0
        priority = 0.60 * uncertainty + 0.40 * disagreement + rel_ts
        if disagreement >= 0.25 and disagreement >= uncertainty * 0.8:
            reason = f"Full/Cold disagreement ({pf * 100:.0f}% vs {pc * 100:.0f}%)"
        elif r["verdict"] == "REVIEW" or uncertainty >= 0.45:
            reason = f"Uncertain (P={p * 100:.0f}%)"
        else:
            reason = f"Model P={p * 100:.0f}% ({r['verdict'] or 'scored'})"
        return (priority, reason)

    best_row = None
    best_score = -1e18
    best_reason = ""
    for r in candidates:
        sc, reason = _score_candidate(r)
        if sc > best_score:
            best_score = sc
            best_row = r
            best_reason = reason

    return (
        _serialize_game(
            best_row,
            ai_reviews=(
                _fetch_ai_reviews_for_item(conn, best_row["item_id"])
                if (best_row is not None and best_row["earnest_label"])
                else None
            ),
        )
        if best_row is not None
        else None,
        best_reason,
        remaining_total,
    )


def create_app(db_path: Path | None = None, model_path: Path | None = None) -> FastAPI:
    target_db = db_path or DB_PATH
    target_model = model_path or DEFAULT_MODEL_PATH
    app = FastAPI(title="SteamSieve Earnestness Triage & Explorer")
    undo_stack: list[dict[str, Any]] = []
    retrain_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/blind", response_class=HTMLResponse)
    def blind_index() -> str:
        return BLIND_HTML

    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        with db_session(target_db) as conn:
            stats = _extended_stats(conn)
            stats["can_undo"] = len(undo_stack) > 0
            return stats

    @app.get("/api/next-item")
    def api_next_item(
        mode: str = Query(
            "active",
            pattern="^(active|backtest|disagreement|review|recent|revisit|all_disagreement)$",
        ),
        exclude: str = Query(""),
        release_date: str = Query(""),
        item_id: str | None = Query(None),
    ) -> dict[str, Any]:
        with db_session(target_db) as conn:
            if item_id:
                row = conn.execute(f"{GAME_QUERY} WHERE i.item_id = ?", (item_id,)).fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail=f"Item {item_id} not found.")
                stats = _extended_stats(conn)
                ai_revs = _fetch_ai_reviews_for_item(conn, item_id) if row["earnest_label"] else []
                return {
                    "game": _serialize_game(row, ai_reviews=ai_revs),
                    "queue_reason": "Direct selection",
                    "remaining_unlabeled": stats["unlabeled_count"],
                    "mode": mode,
                    "can_undo": len(undo_stack) > 0,
                }

            exclude_ids = {s.strip() for s in exclude.split(",") if s.strip()}
            game, reason, remaining = pick_next_triage_item(
                conn,
                mode=mode,
                exclude_ids=exclude_ids,
                release_date=release_date.strip() or None,
            )
            return {
                "game": game,
                "queue_reason": reason,
                "remaining_unlabeled": remaining,
                "mode": mode,
                "can_undo": len(undo_stack) > 0,
            }

    @app.post("/api/label")
    def api_label(payload: EarnestnessLabelIn) -> dict[str, Any]:
        norm_label = payload.label.strip().lower()
        if norm_label not in EARNESTNESS_LABELS:
            raise HTTPException(
                status_code=400, detail=f"label must be one of {list(EARNESTNESS_LABELS)}"
            )
        combined_reasons: list[str] = []
        if payload.reject_reason:
            combined_reasons.append(payload.reject_reason)
        if payload.reject_reasons:
            combined_reasons.extend(payload.reject_reasons)
        try:
            norm_reason = format_reject_reasons(combined_reasons, strict=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with db_session(target_db) as conn:
            exists = conn.execute(
                "SELECT 1 FROM items WHERE item_id = ?", (payload.item_id,)
            ).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail=f"Item {payload.item_id} not found.")

            prev = conn.execute(
                "SELECT label, reject_reason, needs_revisit, source, notes FROM earnestness_labels WHERE item_id = ?",
                (payload.item_id,),
            ).fetchone()
            undo_stack.append(
                {
                    "item_id": payload.item_id,
                    "previous": (
                        {
                            "label": prev["label"],
                            "reject_reason": prev["reject_reason"],
                            "needs_revisit": bool(prev["needs_revisit"]),
                            "source": prev["source"],
                            "notes": prev["notes"],
                        }
                        if prev
                        else None
                    ),
                }
            )
            if len(undo_stack) > 200:
                del undo_stack[:-200]

            set_earnestness_label(
                conn,
                payload.item_id,
                norm_label,
                reject_reason=norm_reason,
                needs_revisit=payload.needs_revisit,
                source="web_ui",
                notes=(payload.notes or "").strip() or None,
            )
            stats = _extended_stats(conn)
            stats["can_undo"] = len(undo_stack) > 0
            return {"ok": True, "item_id": payload.item_id, "can_undo": True, "stats": stats}

    @app.post("/api/undo")
    def api_undo() -> dict[str, Any]:
        if not undo_stack:
            raise HTTPException(status_code=404, detail="Nothing to undo.")
        entry = undo_stack.pop()
        item_id = entry["item_id"]
        prev = entry["previous"]

        with db_session(target_db) as conn:
            if prev is None:
                delete_earnestness_label(conn, item_id)
            else:
                set_earnestness_label(
                    conn,
                    item_id,
                    prev["label"],
                    reject_reason=prev["reject_reason"],
                    needs_revisit=prev.get("needs_revisit", False),
                    source=prev["source"],
                    notes=prev["notes"],
                )
            row = conn.execute(f"{GAME_QUERY} WHERE i.item_id = ?", (item_id,)).fetchone()
            stats = _extended_stats(conn)
            stats["can_undo"] = len(undo_stack) > 0
            ai_revs = _fetch_ai_reviews_for_item(conn, item_id) if (row and row["earnest_label"]) else []
            return {
                "ok": True,
                "undone_item_id": item_id,
                "game": _serialize_game(row, ai_reviews=ai_revs) if row else None,
                "can_undo": len(undo_stack) > 0,
                "stats": stats,
            }

    @app.get("/api/blind/next-item")
    def api_blind_next_item(
        reviewer: str = Query("ai-browser"),
        scope: str = Query("human_labeled", pattern="^(human_labeled|unlabeled|all)$"),
        exclude: str = Query(""),
        release_date: str = Query(""),
        appids: str = Query(""),
        item_id: str | None = Query(None),
    ) -> dict[str, Any]:
        """Serve the next blind game dossier (no human labels, no model predictions) for an AI reviewer."""
        norm_reviewer = reviewer.strip() or "ai-browser"
        with db_session(target_db) as conn:
            if item_id:
                row = conn.execute(f"{GAME_QUERY} WHERE i.item_id = ?", (item_id,)).fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail=f"Item {item_id} not found.")
                return {
                    "game": _serialize_blind_game(row),
                    "reviewer": norm_reviewer,
                    "scope": scope,
                    "remaining": 1,
                }

            where = ["i.platform = 'steam'", "ar.item_id IS NULL"]
            params: list[Any] = [norm_reviewer]
            if scope == "human_labeled":
                where.append("e.item_id IS NOT NULL")
            elif scope == "unlabeled":
                where.append("e.item_id IS NULL")

            if release_date.strip():
                from datetime import datetime, timezone

                try:
                    dt = datetime.strptime(release_date.strip(), "%Y-%m-%d").replace(
                        tzinfo=timezone.utc
                    )
                    day_start = int(dt.timestamp())
                    where.append("i.release_ts >= ? AND i.release_ts < ?")
                    params.extend([day_start, day_start + 86400])
                except ValueError:
                    where.append("i.release_date LIKE ?")
                    params.append(f"%{release_date.strip()}%")

            parsed_appids = [int(s.strip()) for s in appids.split(",") if s.strip().isdigit()]
            if parsed_appids:
                ph = ",".join("?" for _ in parsed_appids)
                where.append(f"g.appid IN ({ph})")
                params.extend(parsed_appids)

            sql = f"""
            SELECT
                i.item_id, i.title, i.creator_name, i.publisher_name, i.release_date, i.release_ts,
                g.appid, g.is_free, g.price_cents, g.early_access, g.short_description,
                g.genres_json, g.tags_json, g.header_image, g.screenshots_json,
                g.has_demo, g.achievement_count, g.language_count,
                g.ai_disclosed, g.ai_disclosure_text,
                r.total_reviews, r.positive_ratio, r.pos_median_playtime_hrs,
                r.free_key_pos_ratio, r.slop_keyword_neg_ratio
            FROM items i
            JOIN steam_games g ON g.item_id = i.item_id
            LEFT JOIN steam_reviews_summary r ON r.item_id = i.item_id
            LEFT JOIN earnestness_labels e ON e.item_id = i.item_id
            LEFT JOIN ai_reviews ar ON ar.item_id = i.item_id AND ar.reviewer = ?
            WHERE {' AND '.join(where)}
            ORDER BY i.release_ts DESC, g.appid ASC
            """
            rows = conn.execute(sql, params).fetchall()
            excluded = {s.strip() for s in exclude.split(",") if s.strip()}
            candidates = [r for r in rows if r["item_id"] not in excluded]
            return {
                "game": _serialize_blind_game(candidates[0]) if candidates else None,
                "reviewer": norm_reviewer,
                "scope": scope,
                "remaining": len(rows),
            }

    @app.post("/api/ai-label")
    def api_ai_label(payload: AiReviewIn) -> dict[str, Any]:
        """Record an independent AI review in ai_reviews (never touches human training labels)."""
        norm_label = payload.label.strip().lower()
        if norm_label not in EARNESTNESS_LABELS:
            raise HTTPException(
                status_code=400, detail=f"label must be one of {list(EARNESTNESS_LABELS)}"
            )
        combined_reasons: list[str] = []
        if payload.reject_reason:
            combined_reasons.append(payload.reject_reason)
        if payload.reject_reasons:
            combined_reasons.extend(payload.reject_reasons)
        try:
            norm_reason = format_reject_reasons(combined_reasons, strict=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        norm_reviewer = (payload.reviewer or "ai-browser").strip() or "ai-browser"
        with db_session(target_db) as conn:
            exists = conn.execute(
                "SELECT 1 FROM items WHERE item_id = ?", (payload.item_id,)
            ).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail=f"Item {payload.item_id} not found.")
            set_ai_review(
                conn,
                payload.item_id,
                norm_label,
                reject_reason=norm_reason,
                reviewer=norm_reviewer,
                model_name=payload.model_name,
                reasoning_effort=payload.reasoning_effort,
                confidence=payload.confidence,
                rationale=payload.rationale,
            )
            ai_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM ai_reviews WHERE reviewer = ?", (norm_reviewer,)
                ).fetchone()[0]
            )
            return {
                "ok": True,
                "item_id": payload.item_id,
                "reviewer": norm_reviewer,
                "model_name": (payload.model_name or "").strip() or None,
                "reasoning_effort": (payload.reasoning_effort or "").strip().lower() or None,
                "label": norm_label,
                "reject_reasons": parse_reject_reasons(norm_reason, strict=False),
                "reviewer_total": ai_count,
            }

    @app.get("/api/review-diff")
    def api_review_diff(
        reviewer: str = Query(""),
        filter_mode: str = Query("disagreements", pattern="^(disagreements|major|all)$"),
    ) -> dict[str, Any]:
        with db_session(target_db) as conn:
            report = compute_human_ai_diff(conn, reviewer=reviewer.strip() or None)
            items = report["items"]
            if filter_mode == "disagreements":
                items = [it for it in items if not it["agree"]]
            elif filter_mode == "major":
                items = [it for it in items if it["is_major_flip"]]
            report["filtered_items"] = items
            report["filter_mode"] = filter_mode
            return report

    @app.post("/api/retrain")
    def api_retrain() -> dict[str, Any]:
        if not retrain_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Retrain already in progress.")
        try:
            with db_session(target_db) as conn:
                report = train_earnestness_models(conn, model_path=target_model)
                n_scored = score_all_items(conn, model_path=target_model)
                stats = _extended_stats(conn)
                stats["can_undo"] = len(undo_stack) > 0
                return {
                    "ok": True,
                    "version": report["version"],
                    "n_labeled": report["n_labeled"],
                    "n_scored": n_scored,
                    "full_roc_auc": report["full_cv"]["roc_auc"],
                    "cold_roc_auc": report["cold_cv"]["roc_auc"],
                    "full_reject_pr_auc": report["full_cv"]["reject_pr_auc"],
                    "stats": stats,
                }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            retrain_lock.release()

    # Legacy pairwise/anchor endpoints kept for backwards compatibility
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
            stats = _extended_stats(conn)
            return {"ok": True, "label_id": label_id, "stats": stats}

    @app.post("/api/anchor")
    def api_anchor(anchor: AnchorIn) -> dict[str, Any]:
        if anchor.effort_tier not in ANCHOR_TIER_SCORES:
            raise HTTPException(status_code=400, detail="Invalid effort_tier")
        with db_session(target_db) as conn:
            set_anchor_label(conn, anchor.item_id, anchor.effort_tier, notes=anchor.notes)
            return {"ok": True, "stats": _extended_stats(conn)}

    @app.get("/api/games")
    def api_games(
        sort: str = Query("lowest", pattern="^(lowest|highest|disagreement|uncertain|recent)$"),
        q: str = Query(""),
        verdict: str = Query(""),
        label_filter: str = Query(""),
        ai_only: bool = Query(False),
        limit: int = Query(100, ge=1, le=300),
    ) -> list[dict[str, Any]]:
        where = ["i.platform = 'steam'"]
        params: list[Any] = []
        if q.strip():
            where.append(
                "(i.title LIKE ? OR i.publisher_name LIKE ? OR i.creator_name LIKE ? OR i.release_date LIKE ?)"
            )
            like = f"%{q.strip()}%"
            params.extend([like, like, like, like])
        if ai_only:
            where.append("g.ai_disclosed = 1")
        if verdict.strip().upper() in VERDICTS:
            where.append("p.verdict = ?")
            params.append(verdict.strip().upper())

        lf = label_filter.strip().lower()
        if lf == "unlabeled":
            where.append("e.item_id IS NULL")
        elif lf == "labeled":
            where.append("e.item_id IS NOT NULL")
        elif lf == "revisit":
            where.append("e.needs_revisit = 1")
        elif lf in EARNESTNESS_LABELS:
            where.append("e.label = ?")
            params.append(lf)

        p_expr = "COALESCE(p.p_earnest, p.effort_score / 100.0)"
        p_full_expr = "COALESCE(p.p_earnest_full, p.p_earnest, p.effort_score / 100.0)"
        p_cold_expr = "COALESCE(p.p_earnest_cold, p.cold_start_score / 100.0)"

        if sort == "lowest":
            order = f"CASE WHEN {p_expr} IS NULL THEN 1 ELSE 0 END, {p_expr} ASC, i.release_ts DESC"
        elif sort == "highest":
            order = f"CASE WHEN {p_expr} IS NULL THEN 1 ELSE 0 END, {p_expr} DESC, i.release_ts DESC"
        elif sort == "disagreement":
            order = (
                f"CASE WHEN {p_full_expr} IS NULL OR {p_cold_expr} IS NULL THEN 1 ELSE 0 END, "
                f"ABS({p_full_expr} - {p_cold_expr}) DESC, i.release_ts DESC"
            )
        elif sort == "uncertain":
            order = (
                f"CASE WHEN {p_expr} IS NULL THEN 1 ELSE 0 END, "
                f"ABS({p_expr} - 0.5) ASC, i.release_ts DESC"
            )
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
<title>SteamSieve — Earnestness Triage & Explorer</title>
<style>
  :root {
    --bg: #0f141c; --card: #18212e; --card-alt: #131b26; --border: #2a374b; --text: #e6edf3;
    --muted: #8b9bb4; --accent: #58a6ff; --good: #3fb950; --warn: #d29922; --bad: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; padding: 12px 24px; background: #141b26; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  .header-left, .header-right { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .tabs { display: flex; gap: 8px; }
  .tab { background: transparent; border: 1px solid var(--border); color: var(--muted); padding: 6px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #08101a; border-color: var(--accent); }
  .stats { font-size: 13px; color: var(--muted); }
  .retrain-btn { padding: 7px 14px; border-radius: 6px; border: 1px solid rgba(88,166,255,0.5); background: rgba(88,166,255,0.14); color: #9ecbff; font-weight: 700; font-size: 13px; cursor: pointer; }
  .retrain-btn:hover { background: rgba(88,166,255,0.24); color: #fff; }
  .retrain-btn:disabled { opacity: 0.55; cursor: wait; }
  .toast { position: fixed; bottom: 18px; right: 20px; background: #1d293a; border: 1px solid var(--accent); color: var(--text); padding: 10px 16px; border-radius: 8px; font-size: 13px; box-shadow: 0 8px 24px rgba(0,0,0,0.45); z-index: 1000; display: none; max-width: 460px; }
  main { max-width: 1260px; margin: 0 auto; padding: 18px 24px 40px; }
  .queue-bar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
  .queue-controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  select, input[type="text"] { padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--text); font-size: 13px; }
  .triage-shell { max-width: 960px; margin: 0 auto; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .hero { display: grid; grid-template-columns: 360px 1fr; gap: 0; border-bottom: 1px solid var(--border); }
  @media (max-width: 820px) { .hero { grid-template-columns: 1fr; } }
  .header-img { width: 100%; height: 100%; min-height: 170px; object-fit: cover; background: #0b0f16; display: block; }
  .hero-info { padding: 14px 18px; display: flex; flex-direction: column; gap: 10px; }
  .title-row { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
  .title-row a { color: var(--text); text-decoration: none; font-size: 21px; font-weight: 700; }
  .title-row a:hover { color: var(--accent); text-decoration: underline; }
  .price { font-size: 15px; font-weight: 700; color: #c9d5e3; white-space: nowrap; }
  .meta { font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px; }
  .ext-links { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .ext-link { font-size: 12px; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card-alt); color: #9ecbff; text-decoration: none; font-weight: 600; display: inline-flex; align-items: center; gap: 5px; }
  .ext-link:hover { border-color: var(--accent); color: #fff; }
  .ext-link.steam-primary { background: linear-gradient(135deg, #1b9cfc 0%, #1a73e8 100%); border-color: #66c0f4; color: #ffffff; font-size: 14px; font-weight: 800; padding: 8px 16px; border-radius: 7px; box-shadow: 0 3px 12px rgba(27,156,252,0.35); letter-spacing: 0.2px; }
  .ext-link.steam-primary:hover { filter: brightness(1.12); color: #ffffff; box-shadow: 0 4px 16px rgba(102,192,244,0.5); }
  .ext-link.yt { color: #ff8b85; }
  .body { padding: 16px 18px; display: flex; flex-direction: column; gap: 14px; }
  .model-box { display: grid; grid-template-columns: 240px 1fr; gap: 14px; padding: 12px 14px; border-radius: 8px; background: var(--card-alt); border: 1px solid var(--border); }
  @media (max-width: 720px) { .model-box { grid-template-columns: 1fr; } }
  .verdict-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 12px; text-align: center; }
  .pill-pass { background: rgba(63,185,80,0.2); color: #7ee787; border: 1px solid rgba(63,185,80,0.4); }
  .pill-review { background: rgba(210,153,34,0.2); color: #f0c05a; border: 1px solid rgba(210,153,34,0.4); }
  .pill-filter { background: rgba(248,81,73,0.2); color: #ff8b85; border: 1px solid rgba(248,81,73,0.4); }
  .pill-queue { background: rgba(88,166,255,0.16); color: #9ecbff; border: 1px solid rgba(88,166,255,0.35); font-size: 11px; }
  .reasons { margin: 0; padding-left: 18px; font-size: 12px; color: #b9c9dc; line-height: 1.5; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; }
  .badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #223044; color: #c5d4e8; }
  .badge.ai { background: rgba(248,81,73,0.18); color: #ff8b85; border: 1px solid rgba(248,81,73,0.4); }
  .badge.demo { background: rgba(63,185,80,0.18); color: #7ee787; }
  .ai-box { font-size: 12px; padding: 9px 12px; border-radius: 6px; background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.35); color: #ffb3ae; }
  .desc { font-size: 14px; line-height: 1.5; color: #d0dbe8; }
  .shots { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  @media (max-width: 720px) { .shots { grid-template-columns: repeat(2, 1fr); } }
  .shots img { width: 100%; aspect-ratio: 16/9; object-fit: cover; border-radius: 6px; border: 1px solid var(--border); display: block; }
  .forensics { font-size: 12px; color: var(--muted); display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; padding-top: 10px; border-top: 1px solid var(--border); }
  @media (max-width: 720px) { .forensics { grid-template-columns: repeat(2, 1fr); } }
  .forensics div strong { color: var(--text); display: block; font-size: 13px; margin-top: 2px; }
  .triage-panel { margin-top: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; display: flex; flex-direction: column; gap: 12px; }
  .primary-actions { display: grid; grid-template-columns: 1fr 1fr 1fr auto; gap: 10px; }
  @media (max-width: 720px) { .primary-actions { grid-template-columns: 1fr; } }
  .btn { padding: 12px 16px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-alt); color: var(--text); font-size: 14px; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 8px; }
  .btn:hover { filter: brightness(1.14); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-earnest { background: rgba(63,185,80,0.22); border-color: var(--good); color: #9cf2a6; }
  .btn-borderline { background: rgba(210,153,34,0.22); border-color: var(--warn); color: #f6ce74; }
  .btn-reject { background: rgba(248,81,73,0.22); border-color: var(--bad); color: #ffa09a; }
  .btn:disabled { opacity: 0.35; filter: grayscale(0.85); cursor: not-allowed; }
  .reason-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .reason-bar span { font-size: 12px; color: var(--muted); }
  .reason-btn { font-size: 12px; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(248,81,73,0.38); background: rgba(248,81,73,0.08); color: #ffb3ae; cursor: pointer; font-weight: 600; transition: all 0.1s ease; }
  .reason-btn:hover { background: rgba(248,81,73,0.2); color: #fff; }
  .reason-btn.selected { background: rgba(248,81,73,0.38); border-color: #ff6b63; color: #fff; box-shadow: 0 0 0 1px rgba(255,107,99,0.5); }
  .reason-clear { font-size: 11px; padding: 4px 8px; border-radius: 5px; border: 1px solid var(--border); background: transparent; color: var(--muted); cursor: pointer; }
  .reason-clear:hover { color: var(--text); border-color: var(--accent); }
  .revisit-btn { font-size: 12px; padding: 7px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--card-alt); color: var(--muted); cursor: pointer; font-weight: 700; white-space: nowrap; }
  .revisit-btn:hover { border-color: var(--warn); color: var(--text); }
  .revisit-btn.active { background: rgba(210,153,34,0.28); border-color: var(--warn); color: #ffd97d; box-shadow: 0 0 0 1px rgba(210,153,34,0.45); }
  .pill-revisit { background: rgba(210,153,34,0.22); color: #ffd97d; border: 1px solid rgba(210,153,34,0.45); font-size: 10px; }
  .notes-row { display: flex; gap: 8px; align-items: center; }
  .notes-row input { flex: 1; }
  .notes-row input.other-highlight { border-color: #ff6b63; box-shadow: 0 0 0 1px rgba(255,107,99,0.45); }
  .btn:disabled { opacity: 0.35; filter: grayscale(0.85); cursor: not-allowed; }
  .btn:disabled:hover { filter: grayscale(0.85); }
  .kbd { font-size: 11px; opacity: 0.8; padding: 1px 6px; border-radius: 4px; background: rgba(0,0,0,0.32); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .toolbar { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; align-items: center; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .inline-btns { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 4px; }
  .mini-btn { font-size: 11px; padding: 3px 7px; border-radius: 5px; border: 1px solid var(--border); background: var(--card-alt); color: var(--text); cursor: pointer; font-weight: 600; }
  .mini-btn:hover { border-color: var(--accent); }
  .ai-rev-box { font-size: 12px; padding: 10px 12px; border-radius: 8px; background: rgba(88,166,255,0.09); border: 1px solid rgba(88,166,255,0.35); color: #cde2ff; }
  .diff-kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 14px; }
  @media (max-width: 820px) { .diff-kpis { grid-template-columns: repeat(2, 1fr); } }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .k-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .matrix-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin-bottom: 16px; max-width: 520px; }
  .matrix-box table { font-size: 12px; }
  .matrix-box th, .matrix-box td { padding: 5px 8px; text-align: center; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <div class="header-left">
    <h1>SteamSieve</h1>
    <div class="tabs">
      <button class="tab active" id="tab-triage" onclick="switchTab('triage')">Triage Queue</button>
      <button class="tab" id="tab-browse" onclick="switchTab('browse')">Browse &amp; Scores</button>
      <button class="tab" id="tab-diff" onclick="switchTab('diff')">Human vs. AI</button>
    </div>
  </div>
  <div class="header-right">
    <div class="stats" id="stats">Loading...</div>
    <button class="retrain-btn" id="retrain-btn" onclick="retrainModel()">Retrain &amp; Rescore</button>
  </div>
</header>

<main>
  <section id="view-triage" class="triage-shell">
    <div class="queue-bar">
      <div class="queue-controls">
        <label style="font-size:13px;color:var(--muted);">Queue:</label>
        <select id="queue-mode" onchange="onModeChange()">
          <option value="active">Active Learning (Uncertain + Disagreement Only)</option>
          <option value="backtest">Backtest Audit (Balanced PASS / FILTER / REVIEW)</option>
          <option value="review">Review Zone Only (35%–70%)</option>
          <option value="disagreement">Full vs. Cold Disagreement (&ge;20%)</option>
          <option value="recent">All Unlabeled (Newest First)</option>
          <option value="revisit">Flagged to Revisit</option>
          <option value="all_disagreement">Audit All Full/Cold Disagreements</option>
        </select>
        <input type="text" id="queue-date" placeholder="Date (YYYY-MM-DD)" onchange="onModeChange()" style="width:140px;" />
        <span id="remaining-badge" style="font-size:13px;color:var(--muted);"></span>
      </div>
      <div class="queue-controls">
        <button class="btn" style="padding:7px 12px;font-size:12px;" id="undo-btn" onclick="undoLast()" disabled>
          Undo Last <span class="kbd">Z</span>
        </button>
      </div>
    </div>

    <div id="triage-card"></div>

    <div class="triage-panel" id="triage-controls">
      <div class="reason-bar" id="reason-bar">
        <span>Select reason(s) to unlock Borderline / Reject:</span>
        <button class="reason-btn" data-reason="asset_flip" onclick="toggleReason('asset_flip')">Asset Flip <span class="kbd">Q</span></button>
        <button class="reason-btn" data-reason="idle_farm" onclick="toggleReason('idle_farm')">Idle / Drop Farm <span class="kbd">W</span></button>
        <button class="reason-btn" data-reason="cash_grab" onclick="toggleReason('cash_grab')">Cash Grab <span class="kbd">A</span></button>
        <button class="reason-btn" data-reason="ai_clone" onclick="toggleReason('ai_clone')">AI Clone <span class="kbd">F</span></button>
        <button class="reason-btn" data-reason="unrefined_ai_overuse" onclick="toggleReason('unrefined_ai_overuse')">Unrefined AI Overuse <span class="kbd">V</span></button>
        <button class="reason-btn" data-reason="low_effort_derivation" onclick="toggleReason('low_effort_derivation')">Low Effort Derivation <span class="kbd">D</span></button>
        <button class="reason-btn" data-reason="thin_prototype" onclick="toggleReason('thin_prototype')">Thin / Hollow Prototype <span class="kbd">T</span></button>
        <button class="reason-btn" data-reason="joke_or_test" onclick="toggleReason('joke_or_test')">Joke / Test <span class="kbd">G</span></button>
        <button class="reason-btn" data-reason="other" onclick="toggleReason('other')">Other <span class="kbd">X</span></button>
        <button class="reason-clear" onclick="clearReasons()">Clear</button>
      </div>
      <div class="notes-row">
        <button class="revisit-btn" id="revisit-toggle" onclick="toggleRevisit()">Not Confident — Revisit Later <span class="kbd">U</span></button>
        <input type="text" id="label-notes" placeholder="Optional short note (add details for 'Other' here)..." />
      </div>
      <div class="primary-actions">
        <button class="btn btn-earnest" onclick="submitLabel('earnest')">Earnest <span class="kbd">1 / E</span></button>
        <button class="btn btn-borderline" id="borderline-btn" onclick="submitLabel('borderline')" disabled>Borderline <span class="kbd">2 / B</span></button>
        <button class="btn btn-reject" id="reject-btn" onclick="submitLabel('reject')" disabled>Reject <span class="kbd">3 / R</span></button>
        <button class="btn" onclick="skipCurrent()">Skip <span class="kbd">S</span></button>
      </div>
    </div>
  </section>

  <section id="view-browse" class="hidden">
    <div class="toolbar">
      <input type="text" id="q" placeholder="Filter by title, dev, publisher, or date (e.g. Nov 15, 2026)..." oninput="loadGames()" style="min-width:290px;" />
      <select id="sort" onchange="loadGames()">
        <option value="lowest">Lowest P(Earnest) First</option>
        <option value="highest">Highest P(Earnest) First</option>
        <option value="disagreement">Biggest Full/Cold Disagreement</option>
        <option value="uncertain">Most Uncertain (Near 50%)</option>
        <option value="recent">Most Recently Released</option>
      </select>
      <select id="verdict-filter" onchange="loadGames()">
        <option value="">All Verdicts</option>
        <option value="FILTER">FILTER</option>
        <option value="REVIEW">REVIEW</option>
        <option value="PASS">PASS</option>
      </select>
      <select id="label-filter" onchange="loadGames()">
        <option value="">All Labels</option>
        <option value="unlabeled">Unlabeled Only</option>
        <option value="labeled">Labeled Only</option>
        <option value="revisit">Flagged to Revisit</option>
        <option value="earnest">Earnest</option>
        <option value="borderline">Borderline</option>
        <option value="reject">Reject</option>
      </select>
      <label style="font-size:13px; color:var(--muted);">
        <input type="checkbox" id="ai_only" onchange="loadGames()" /> AI-disclosed only
      </label>
    </div>
    <table>
      <thead>
        <tr>
          <th>P(Earnest)</th>
          <th>Label</th>
          <th>Game</th>
          <th>Publisher / Dev</th>
          <th>Signals</th>
          <th>Top SHAP Reasons</th>
        </tr>
      </thead>
      <tbody id="games-body"></tbody>
    </table>
  </section>

  <section id="view-diff" class="hidden">
    <div class="toolbar">
      <label style="font-size:13px;color:var(--muted);">AI Reviewer:</label>
      <select id="diff-reviewer" onchange="loadDiff()"></select>
      <select id="diff-filter" onchange="loadDiff()">
        <option value="disagreements">Disagreements Only</option>
        <option value="major">Major Flips Only (Earnest ↔ Reject)</option>
        <option value="all">All Reviewed Overlap</option>
      </select>
      <span id="diff-meta" style="font-size:13px;color:var(--muted);"></span>
    </div>
    <div id="diff-summary"></div>
    <div id="diff-table-wrap"></div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
let currentGame = null;
let skippedIds = new Set();
let selectedReasons = new Set();
let needsRevisit = false;
let toastTimer = null;

function syncRevisitUI() {
  const btn = document.getElementById('revisit-toggle');
  if (!btn) return;
  btn.classList.toggle('active', needsRevisit);
  btn.innerHTML = needsRevisit
    ? `✓ Flagged: Revisit Later <span class="kbd">U</span>`
    : `Not Confident — Revisit Later <span class="kbd">U</span>`;
}

function toggleRevisit() {
  needsRevisit = !needsRevisit;
  syncRevisitUI();
}

function syncReasonUI() {
  document.querySelectorAll('#reason-bar .reason-btn').forEach(btn => {
    const r = btn.dataset.reason;
    btn.classList.toggle('selected', selectedReasons.has(r));
  });
  const n = selectedReasons.size;
  const hasReason = n > 0;
  const suffix = `${n} ${n === 1 ? 'reason' : 'reasons'}`;
  const bordBtn = document.getElementById('borderline-btn');
  if (bordBtn) {
    bordBtn.disabled = !hasReason;
    bordBtn.title = hasReason ? '' : 'Select at least one reason above first';
    bordBtn.innerHTML = hasReason
      ? `Borderline (${suffix}) <span class="kbd">2 / B</span>`
      : `Borderline <span class="kbd">2 / B</span>`;
  }
  const rejBtn = document.getElementById('reject-btn');
  if (rejBtn) {
    rejBtn.disabled = !hasReason;
    rejBtn.title = hasReason ? '' : 'Select at least one reason above first';
    rejBtn.innerHTML = hasReason
      ? `Reject (${suffix}) <span class="kbd">R / Enter</span>`
      : `Reject <span class="kbd">3 / R</span>`;
  }
  const notesEl = document.getElementById('label-notes');
  if (notesEl) {
    const otherOn = selectedReasons.has('other');
    notesEl.classList.toggle('other-highlight', otherOn);
    notesEl.placeholder = otherOn
      ? "Describe your 'Other' reason here..."
      : "Optional short note (add details for 'Other' here)...";
  }
}

function toggleReason(reason) {
  const turningOn = !selectedReasons.has(reason);
  if (turningOn) selectedReasons.add(reason);
  else selectedReasons.delete(reason);
  syncReasonUI();
  if (reason === 'other' && turningOn) {
    const notesEl = document.getElementById('label-notes');
    if (notesEl) notesEl.focus();
  }
}

function clearReasons() {
  selectedReasons.clear();
  syncReasonUI();
}

function setReasonsFromGame(g) {
  selectedReasons.clear();
  if (g && Array.isArray(g.reject_reasons)) {
    g.reject_reasons.forEach(r => selectedReasons.add(r));
  }
  needsRevisit = !!(g && g.needs_revisit);
  syncReasonUI();
  syncRevisitUI();
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtPct(v) { return v == null ? '—' : Math.round(v * 100) + '%'; }
function fmtHrs(v) { return v == null ? '—' : v.toFixed(1) + 'h'; }

function showToast(msg, ms = 3200) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = 'none'; }, ms);
}

function verdictPillClass(v) {
  if (v === 'PASS') return 'pill-pass';
  if (v === 'FILTER') return 'pill-filter';
  return 'pill-review';
}

function labelBadgeHtml(lbl, reason, reasonsArr = null) {
  if (!lbl) return '<span style="color:var(--muted);font-size:12px;">Unlabeled</span>';
  const cls = lbl === 'earnest' ? 'pill-pass' : (lbl === 'reject' ? 'pill-filter' : 'pill-review');
  const list = Array.isArray(reasonsArr) && reasonsArr.length
    ? reasonsArr
    : (reason ? String(reason).split(',').map(s => s.trim()).filter(Boolean) : []);
  if (!list.length) return `<span class="pill ${cls}">${esc(lbl)}</span>`;
  const badges = list.map(r => `<span class="badge" style="font-size:10px;">${esc(r)}</span>`).join(' ');
  return `<span class="pill ${cls}">${esc(lbl)}</span> ${badges}`;
}

function updateStatsUI(s) {
  const revPart = s.revisit_count ? ` · Revisit: ${s.revisit_count}` : '';
  document.getElementById('stats').textContent =
    `Games: ${s.steam_games} · Labeled: ${s.earnestness_labels} (E:${s.earnest_count} B:${s.borderline_count} R:${s.reject_count}${revPart}) · Unlabeled: ${s.unlabeled_count}`;
  document.getElementById('undo-btn').disabled = !s.can_undo;
}

async function refreshStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  updateStatsUI(s);
}

function renderTriageCard(g, queueReason) {
  const price = g.is_free ? 'Free' : (g.price_usd != null ? '$' + g.price_usd.toFixed(2) : 'N/A');
  const shots = (g.screenshots || []).map(u => `<a href="${esc(u)}" target="_blank" rel="noopener"><img src="${esc(u)}" loading="lazy" /></a>`).join('');
  const tags = (g.tags || []).map(t => `<span class="badge">${esc(t)}</span>`).join('');
  const ytUrl = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(g.title + ' gameplay');
  const googleUrl = 'https://www.google.com/search?q=' + encodeURIComponent(g.title + ' steam game');
  const steamdbUrl = 'https://steamdb.info/app/' + encodeURIComponent(g.appid) + '/';
  const reasonsHtml = (g.reasons || []).slice(0, 4).map(r => `<li>${esc(r)}</li>`).join('') || '<li>No SHAP reasons yet (run Retrain &amp; Rescore).</li>';

  const aiRevHtml = (g.ai_reviews && g.ai_reviews.length)
    ? g.ai_reviews.map(ar => {
      const mInfo = ar.model_name
        ? `${ar.model_name}${ar.reasoning_effort ? ' · ' + ar.reasoning_effort : ''}`
        : (ar.reasoning_effort ? `effort: ${ar.reasoning_effort}` : '');
      return `
      <div class="ai-rev-box">
        <strong>Independent AI Review (${esc(ar.reviewer)}):</strong>
        ${mInfo ? `<span class="badge" style="margin-right:4px;">${esc(mInfo)}</span>` : ''}
        ${labelBadgeHtml(ar.label, ar.reject_reason, ar.reject_reasons)}
        ${ar.confidence != null ? `<span style="color:var(--muted);margin-left:6px;">conf ${fmtPct(ar.confidence)}</span>` : ''}
        ${ar.rationale ? `<div style="margin-top:4px;">${esc(ar.rationale)}</div>` : ''}
      </div>`;
    }).join('')
    : '';

  return `
  <div class="card">
    <div class="hero">
      ${g.header_image ? `<img class="header-img" src="${esc(g.header_image)}" />` : '<div class="header-img"></div>'}
      <div class="hero-info">
        <div class="title-row">
          <a href="${esc(g.store_url)}" target="_blank" rel="noopener">${esc(g.title)}</a>
          <span class="price">${esc(price)}</span>
        </div>
        <div class="meta">
          <span>AppID: <strong>${esc(g.appid)}</strong></span>
          <span>Dev: <strong>${esc(g.developer || 'Unknown')}</strong></span>
          <span>Pub: <strong>${esc(g.publisher || 'Unknown')}</strong></span>
          <span>Rel: ${esc(g.release_date || 'Unknown')}</span>
        </div>
        <div class="ext-links">
          <a class="ext-link steam-primary" href="${esc(g.store_url)}" target="_blank" rel="noopener">Open Steam Page ↗ <span class="kbd">O</span></a>
          <a class="ext-link yt" href="${esc(ytUrl)}" target="_blank" rel="noopener">YouTube Gameplay</a>
          <a class="ext-link" href="${esc(googleUrl)}" target="_blank" rel="noopener">Google</a>
          <a class="ext-link" href="${esc(steamdbUrl)}" target="_blank" rel="noopener">SteamDB</a>
        </div>
        <div class="badges">
          ${g.earnest_label ? labelBadgeHtml(g.earnest_label, g.reject_reason, g.reject_reasons) : ''}
          ${g.needs_revisit ? `<span class="pill pill-revisit">REVISIT</span>` : ''}
          ${g.ai_disclosed ? `<span class="badge ai">AI Disclosed</span>` : ''}
          ${g.has_demo ? `<span class="badge demo">Has Demo</span>` : ''}
          ${g.early_access ? `<span class="badge">Early Access</span>` : ''}
          ${tags}
        </div>
      </div>
    </div>
    <div class="body">
      <div class="model-box">
        <div>
          <div class="verdict-row">
            ${g.p_earnest != null
              ? `<span class="pill ${verdictPillClass(g.verdict)}">${esc(g.verdict || 'SCORED')} · ${fmtPct(g.p_earnest)}</span>`
              : `<span class="pill pill-review">Not Scored</span>`}
            ${queueReason ? `<span class="pill pill-queue">${esc(queueReason)}</span>` : ''}
          </div>
          <div style="font-size:12px;color:var(--muted);line-height:1.6;">
            Full model: <strong style="color:var(--text);">${fmtPct(g.p_earnest_full)}</strong><br/>
            Cold-start: <strong style="color:var(--text);">${fmtPct(g.p_earnest_cold)}</strong><br/>
            Confidence: <strong style="color:var(--text);">${fmtPct(g.confidence)}</strong>
          </div>
        </div>
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:4px;font-weight:600;">Top SHAP Signals</div>
          <ul class="reasons">${reasonsHtml}</ul>
        </div>
      </div>
      ${aiRevHtml}
      ${g.ai_disclosed && g.ai_disclosure_text ? `<div class="ai-box"><strong>AI Disclosure:</strong> ${esc(g.ai_disclosure_text.slice(0, 320))}</div>` : ''}
      <div class="desc">${esc(g.short_description)}</div>
      ${shots ? `<div class="shots">${shots}</div>` : ''}
      <div class="forensics">
        <div>Reviews<strong>${g.total_reviews ?? '—'} (${fmtPct(g.positive_ratio)})</strong></div>
        <div>Pos. Med. Playtime<strong>${fmtHrs(g.pos_median_playtime_hrs)}</strong></div>
        <div>Free/Key Pos %<strong>${fmtPct(g.free_key_pos_ratio)}</strong></div>
        <div>Slop Keyword Neg %<strong>${fmtPct(g.slop_keyword_neg_ratio)}</strong></div>
        <div>Achievements / Langs<strong>${g.achievement_count} / ${g.language_count}</strong></div>
      </div>
    </div>
  </div>`;
}

async function loadNextItem(explicitItemId = null) {
  const mode = document.getElementById('queue-mode').value;
  const qDate = (document.getElementById('queue-date')?.value || '').trim();
  let url = `/api/next-item?mode=${encodeURIComponent(mode)}`;
  if (qDate) url += `&release_date=${encodeURIComponent(qDate)}`;
  if (explicitItemId) {
    url += `&item_id=${encodeURIComponent(explicitItemId)}`;
  } else if (skippedIds.size > 0) {
    url += `&exclude=${encodeURIComponent(Array.from(skippedIds).join(','))}`;
  }

  const res = await fetch(url);
  if (!res.ok) {
    document.getElementById('triage-card').innerHTML = '<p style="color:var(--muted);">Failed to load queue item.</p>';
    return;
  }
  const data = await res.json();
  currentGame = data.game;
  document.getElementById('undo-btn').disabled = !data.can_undo;
  document.getElementById('remaining-badge').textContent =
    data.remaining_unlabeled != null ? `${data.remaining_unlabeled} in queue` : '';

  if (!currentGame) {
    document.getElementById('triage-card').innerHTML = `
      <div class="card" style="padding:28px;text-align:center;">
        <p style="font-size:16px;margin:0 0 10px;">Queue complete!</p>
        <p style="color:var(--muted);font-size:13px;margin:0 0 14px;">All games in this queue have been labeled or skipped.</p>
        <button class="btn" onclick="skippedIds.clear(); loadNextItem();">Reset Skipped</button>
      </div>`;
    document.getElementById('triage-controls').classList.add('hidden');
  } else {
    document.getElementById('triage-card').innerHTML = renderTriageCard(currentGame, data.queue_reason);
    document.getElementById('triage-controls').classList.remove('hidden');
    document.getElementById('label-notes').value = currentGame.label_notes || '';
    setReasonsFromGame(currentGame);
  }
  refreshStats();
}

function syncQueueUrlParams() {
  const mode = document.getElementById('queue-mode').value;
  const qDate = (document.getElementById('queue-date')?.value || '').trim();
  const params = new URLSearchParams(window.location.search);
  if (mode && mode !== 'active') {
    params.set('mode', mode);
  } else {
    params.delete('mode');
  }
  if (qDate) {
    params.set('date', qDate);
  } else {
    params.delete('date');
  }
  const qs = params.toString();
  const nextUrl = window.location.pathname + (qs ? `?${qs}` : '') + window.location.hash;
  window.history.replaceState(null, '', nextUrl);
}

function onModeChange() {
  syncQueueUrlParams();
  skippedIds.clear();
  loadNextItem();
}

async function submitLabel(label) {
  if (!currentGame) return;
  if ((label === 'reject' || label === 'borderline') && selectedReasons.size === 0) {
    showToast('Select at least one reason (or Other) first.');
    return;
  }
  const notes = document.getElementById('label-notes').value.trim() || null;
  const reasons = label === 'earnest' ? [] : Array.from(selectedReasons);
  const item = currentGame;
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      item_id: item.item_id,
      label,
      reject_reasons: reasons,
      needs_revisit: needsRevisit,
      notes
    })
  });
  if (!res.ok) {
    showToast('Failed to save label.');
    return;
  }
  const data = await res.json();
  updateStatsUI(data.stats);
  const tag = reasons.length ? `${label} (${reasons.join(', ')})` : label;
  const revSuffix = needsRevisit ? ' [revisit]' : '';
  showToast(`Labeled "${item.title}" as ${tag}${revSuffix}`);
  skippedIds.delete(item.item_id);
  clearReasons();
  needsRevisit = false;
  syncRevisitUI();
  await loadNextItem();
}

function skipCurrent() {
  if (!currentGame) return;
  skippedIds.add(currentGame.item_id);
  loadNextItem();
}

async function undoLast() {
  const res = await fetch('/api/undo', { method: 'POST' });
  if (!res.ok) {
    showToast('Nothing to undo.');
    return;
  }
  const data = await res.json();
  updateStatsUI(data.stats);
  if (data.game) {
    skippedIds.delete(data.game.item_id);
    currentGame = data.game;
    document.getElementById('triage-card').innerHTML = renderTriageCard(currentGame, 'Undid previous label');
    document.getElementById('triage-controls').classList.remove('hidden');
    document.getElementById('label-notes').value = currentGame.label_notes || '';
    setReasonsFromGame(currentGame);
    showToast(`Undid label for "${data.game.title}"`);
  } else {
    await loadNextItem();
  }
}

async function retrainModel() {
  const btn = document.getElementById('retrain-btn');
  btn.disabled = true;
  btn.textContent = 'Retraining...';
  try {
    const res = await fetch('/api/retrain', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) {
      showToast('Retrain failed: ' + (data.detail || res.statusText), 5000);
      return;
    }
    updateStatsUI(data.stats);
    const fAuc = data.full_roc_auc != null ? data.full_roc_auc.toFixed(3) : 'n/a';
    const cAuc = data.cold_roc_auc != null ? data.cold_roc_auc.toFixed(3) : 'n/a';
    showToast(`Trained ${data.version} · Full AUC ${fAuc} · Cold AUC ${cAuc} · Scored ${data.n_scored} games`, 5000);
    if (!document.getElementById('view-triage').classList.contains('hidden')) {
      await loadNextItem();
    } else {
      await loadGames();
    }
  } finally {
    btn.disabled = false;
    btn.textContent = 'Retrain & Rescore';
  }
}

async function quickLabelFromBrowse(itemId, label) {
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ item_id: itemId, label })
  });
  if (res.ok) {
    const data = await res.json();
    updateStatsUI(data.stats);
    loadGames();
  }
}

function openInTriage(itemId) {
  switchTab('triage');
  loadNextItem(itemId);
}

async function loadGames() {
  const q = encodeURIComponent(document.getElementById('q').value);
  const sort = document.getElementById('sort').value;
  const verdict = encodeURIComponent(document.getElementById('verdict-filter').value);
  const labelFilter = encodeURIComponent(document.getElementById('label-filter').value);
  const aiOnly = document.getElementById('ai_only').checked;
  const res = await fetch(`/api/games?sort=${sort}&q=${q}&verdict=${verdict}&label_filter=${labelFilter}&ai_only=${aiOnly}&limit=150`);
  const games = await res.json();
  document.getElementById('games-body').innerHTML = games.map(g => {
    const ytUrl = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(g.title + ' gameplay');
    const pStr = g.p_earnest != null ? fmtPct(g.p_earnest) : '—';
    const coldStr = g.p_earnest_cold != null ? fmtPct(g.p_earnest_cold) : '—';
    return `
    <tr>
      <td>
        <span class="pill ${verdictPillClass(g.verdict)}">${esc(g.verdict || '—')} ${pStr}</span>
        <div style="font-size:11px;color:var(--muted);margin-top:4px;">Cold: ${coldStr}</div>
      </td>
      <td>
        ${labelBadgeHtml(g.earnest_label, g.reject_reason, g.reject_reasons)}
        ${g.needs_revisit ? `<span class="pill pill-revisit" style="margin-left:4px;">REVISIT</span>` : ''}
        <div class="inline-btns">
          <button class="mini-btn" onclick="quickLabelFromBrowse('${esc(g.item_id)}','earnest')">E</button>
          <button class="mini-btn" onclick="quickLabelFromBrowse('${esc(g.item_id)}','borderline')">B</button>
          <button class="mini-btn" onclick="quickLabelFromBrowse('${esc(g.item_id)}','reject')">R</button>
          <button class="mini-btn" onclick="openInTriage('${esc(g.item_id)}')">Triage</button>
        </div>
      </td>
      <td>
        <a href="${esc(g.store_url)}" target="_blank" rel="noopener" style="color:var(--text);font-weight:600;text-decoration:none;">${esc(g.title)}</a><br>
        <span style="color:var(--muted);font-size:12px;">${esc(g.release_date || '')}</span>
        <div class="ext-links" style="margin-top:4px;">
          <a class="ext-link" style="background:rgba(27,156,252,0.2);border-color:#66c0f4;color:#d6f0ff;" href="${esc(g.store_url)}" target="_blank" rel="noopener">Steam ↗</a>
          <a class="ext-link yt" href="${esc(ytUrl)}" target="_blank" rel="noopener">YouTube</a>
        </div>
      </td>
      <td>${esc(g.publisher || '')}<br><span style="color:var(--muted);font-size:12px;">${esc(g.developer || '')}</span></td>
      <td>${g.ai_disclosed ? '<span class="badge ai">AI</span> ' : ''}${g.total_reviews ?? 0} rev · ${fmtHrs(g.pos_median_playtime_hrs)}</td>
      <td style="font-size:12px;color:#b8c7d9;">${(g.reasons || []).slice(0, 3).map(r => esc(r)).join('<br>')}</td>
    </tr>`;
  }).join('');
}

function switchTab(tab) {
  document.getElementById('tab-triage').classList.toggle('active', tab === 'triage');
  document.getElementById('tab-browse').classList.toggle('active', tab === 'browse');
  document.getElementById('tab-diff').classList.toggle('active', tab === 'diff');
  document.getElementById('view-triage').classList.toggle('hidden', tab !== 'triage');
  document.getElementById('view-browse').classList.toggle('hidden', tab !== 'browse');
  document.getElementById('view-diff').classList.toggle('hidden', tab !== 'diff');
  if (tab === 'browse') loadGames();
  if (tab === 'diff') loadDiff();
}

async function quickLabelFromDiff(itemId, label) {
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ item_id: itemId, label })
  });
  if (res.ok) {
    const data = await res.json();
    updateStatsUI(data.stats);
    showToast('Updated human label');
    loadDiff();
  }
}

async function loadDiff() {
  const revSel = document.getElementById('diff-reviewer');
  const reviewer = revSel.value || '';
  const filterMode = document.getElementById('diff-filter').value;
  const res = await fetch(`/api/review-diff?reviewer=${encodeURIComponent(reviewer)}&filter_mode=${encodeURIComponent(filterMode)}`);
  const d = await res.json();

  const revs = d.available_reviewers || [];
  revSel.innerHTML = revs.length
    ? revs.map(r => {
      const tag = r.model_name
        ? ` · ${r.model_name}${r.reasoning_effort ? ' (' + r.reasoning_effort + ')' : ''}`
        : '';
      return `<option value="${esc(r.reviewer)}" ${r.reviewer === d.reviewer ? 'selected' : ''}>${esc(r.reviewer)}${esc(tag)} [${r.count}]</option>`;
    }).join('')
    : '<option value="">No AI reviews yet</option>';

  const modelMeta = d.model_name
    ? `Model: ${d.model_name}${d.reasoning_effort ? ' (effort: ' + d.reasoning_effort + ')' : ''} · `
    : (d.reasoning_effort ? `Effort: ${d.reasoning_effort} · ` : '');
  document.getElementById('diff-meta').textContent = d.reviewer
    ? `${modelMeta}Human-only: ${d.human_only_count} · AI-only (blind waiting for you): ${d.ai_only_count}`
    : '';

  if (!d.reviewer) {
    document.getElementById('diff-summary').innerHTML = `
      <div class="card" style="padding:20px;">
        <p style="margin:0 0 8px;font-weight:700;">No independent AI reviews imported yet.</p>
        <p style="margin:0;font-size:13px;color:var(--muted);line-height:1.6;">
          1. Export a blind review packet (zero human labels, zero model scores):<br/>
          <code>steamsieve export-review-packet data/blind_packet.json --scope human_labeled</code><br/>
          2. Have an independent AI review it and import the results:<br/>
          <code>steamsieve import-ai-reviews data/ai_reviews.jsonl --reviewer gemini</code>
        </p>
      </div>`;
    document.getElementById('diff-table-wrap').innerHTML = '';
    return;
  }

  const agreeStr = d.exact_agreement_rate != null ? fmtPct(d.exact_agreement_rate) : '—';
  const kappaStr = d.cohen_kappa != null ? d.cohen_kappa.toFixed(3) : '—';
  const m = d.confusion_matrix;
  document.getElementById('diff-summary').innerHTML = `
    <div class="diff-kpis">
      <div class="kpi"><div class="k-lbl">Overlap</div><div class="k-val">${d.overlap_count}</div></div>
      <div class="kpi"><div class="k-lbl">Exact Agreement</div><div class="k-val">${agreeStr}</div></div>
      <div class="kpi"><div class="k-lbl">Cohen's Kappa</div><div class="k-val">${kappaStr}</div></div>
      <div class="kpi"><div class="k-lbl">Major Flips (E↔R)</div><div class="k-val" style="color:var(--bad);">${d.major_flip_count}</div></div>
      <div class="kpi"><div class="k-lbl">Bias Check</div><div class="k-val" style="font-size:14px;">You stricter: ${d.human_stricter_count}<br/>AI stricter: ${d.ai_stricter_count}</div></div>
    </div>
    <div class="matrix-box">
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;font-weight:600;">Confusion Matrix (Rows = Human, Cols = AI: ${esc(d.reviewer)})</div>
      <table>
        <thead><tr><th>Human \\ AI</th><th>Earnest</th><th>Borderline</th><th>Reject</th></tr></thead>
        <tbody>
          <tr><th>Earnest</th><td>${m.earnest.earnest}</td><td>${m.earnest.borderline}</td><td style="color:var(--bad);font-weight:700;">${m.earnest.reject}</td></tr>
          <tr><th>Borderline</th><td>${m.borderline.earnest}</td><td>${m.borderline.borderline}</td><td>${m.borderline.reject}</td></tr>
          <tr><th>Reject</th><td style="color:var(--bad);font-weight:700;">${m.reject.earnest}</td><td>${m.reject.borderline}</td><td>${m.reject.reject}</td></tr>
        </tbody>
      </table>
    </div>`;

  const items = d.filtered_items || [];
  if (!items.length) {
    document.getElementById('diff-table-wrap').innerHTML = '<p style="color:var(--muted);">No items match this filter.</p>';
    return;
  }

  document.getElementById('diff-table-wrap').innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Game</th>
          <th>Human Review</th>
          <th>AI Review (${esc(d.reviewer)})</th>
          <th>Model</th>
        </tr>
      </thead>
      <tbody>
        ${items.map(it => `
          <tr>
            <td>
              <a href="${esc(it.store_url)}" target="_blank" rel="noopener" style="color:var(--text);font-weight:600;text-decoration:none;">${esc(it.title)}</a><br/>
              <span style="font-size:12px;color:var(--muted);">${esc(it.publisher || '')} · ${esc(it.release_date || '')}</span>
              ${it.is_major_flip ? '<div style="margin-top:4px;"><span class="pill pill-filter" style="font-size:10px;">MAJOR FLIP</span></div>' : ''}
            </td>
            <td>
              ${labelBadgeHtml(it.human_label, null, it.human_reasons)}
              ${it.human_needs_revisit ? `<span class="pill pill-revisit" style="margin-left:4px;">REVISIT</span>` : ''}
              ${it.human_notes ? `<div style="font-size:12px;color:var(--muted);margin-top:4px;">${esc(it.human_notes)}</div>` : ''}
              <div class="inline-btns">
                <button class="mini-btn" onclick="quickLabelFromDiff('${esc(it.item_id)}','earnest')">Set E</button>
                <button class="mini-btn" onclick="quickLabelFromDiff('${esc(it.item_id)}','borderline')">Set B</button>
                <button class="mini-btn" onclick="quickLabelFromDiff('${esc(it.item_id)}','reject')">Set R</button>
                <button class="mini-btn" onclick="openInTriage('${esc(it.item_id)}')">Re-examine</button>
              </div>
            </td>
            <td>
              ${labelBadgeHtml(it.ai_label, null, it.ai_reasons)}
              ${it.ai_confidence != null ? `<span style="font-size:11px;color:var(--muted);margin-left:4px;">(${fmtPct(it.ai_confidence)})</span>` : ''}
              ${it.ai_model_name || it.ai_reasoning_effort ? `<div style="font-size:11px;color:var(--muted);margin-top:3px;">${esc(it.ai_model_name || '')}${it.ai_model_name && it.ai_reasoning_effort ? ' · ' : ''}${it.ai_reasoning_effort ? 'effort: ' + esc(it.ai_reasoning_effort) : ''}</div>` : ''}
              ${it.ai_rationale ? `<div style="font-size:12px;color:#cde2ff;margin-top:4px;max-width:420px;">${esc(it.ai_rationale)}</div>` : ''}
            </td>
            <td>
              ${it.p_earnest != null ? `<span class="pill ${verdictPillClass(it.verdict)}">${esc(it.verdict || '')} ${fmtPct(it.p_earnest)}</span>` : '—'}
              ${it.p_earnest_cold != null ? `<div style="font-size:11px;color:var(--muted);margin-top:4px;">Cold: ${fmtPct(it.p_earnest_cold)}</div>` : ''}
            </td>
          </tr>`).join('')}
      </tbody>
    </table>`;
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
  if (document.getElementById('view-triage').classList.contains('hidden')) return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); undoLast(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (k === '1' || k === 'e') submitLabel('earnest');
  else if (k === '2' || k === 'b') submitLabel('borderline');
  else if (k === '3' || k === 'r') submitLabel('reject');
  else if (k === 'enter' && selectedReasons.size > 0) { e.preventDefault(); submitLabel('reject'); }
  else if (k === 'q') toggleReason('asset_flip');
  else if (k === 'w') toggleReason('idle_farm');
  else if (k === 'a') toggleReason('cash_grab');
  else if (k === 'f') toggleReason('ai_clone');
  else if (k === 'v') toggleReason('unrefined_ai_overuse');
  else if (k === 'd') toggleReason('low_effort_derivation');
  else if (k === 't') toggleReason('thin_prototype');
  else if (k === 'g') toggleReason('joke_or_test');
  else if (k === 'x') toggleReason('other');
  else if (k === 'u') toggleRevisit();
  else if (k === 'o' && currentGame && currentGame.store_url) { window.open(currentGame.store_url, '_blank', 'noopener'); }
  else if (k === 'escape') clearReasons();
  else if (k === 's') skipCurrent();
  else if (k === 'z') undoLast();
});

const urlParams = new URLSearchParams(window.location.search);
if (urlParams.get('mode')) document.getElementById('queue-mode').value = urlParams.get('mode');
if (urlParams.get('date')) document.getElementById('queue-date').value = urlParams.get('date');
loadNextItem();
</script>
</body>
</html>
"""

BLIND_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SteamSieve — Blind AI Reviewer</title>
<style>
  :root {
    --bg: #0f141c; --card: #18212e; --card-alt: #131b26; --border: #2a374b; --text: #e6edf3;
    --muted: #8b9bb4; --accent: #58a6ff; --good: #3fb950; --warn: #d29922; --bad: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; padding: 12px 24px; background: #141b26; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 18px; }
  .pill-blind { font-size: 11px; padding: 3px 9px; border-radius: 999px; background: rgba(88,166,255,0.18); color: #9ecbff; border: 1px solid rgba(88,166,255,0.4); font-weight: 700; }
  main { max-width: 960px; margin: 0 auto; padding: 18px 24px 40px; }
  .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
  select, input[type="text"], input[type="number"], textarea { padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--text); font-size: 13px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .hero { display: grid; grid-template-columns: 360px 1fr; border-bottom: 1px solid var(--border); }
  @media (max-width: 820px) { .hero { grid-template-columns: 1fr; } }
  .header-img { width: 100%; height: 100%; min-height: 170px; object-fit: cover; background: #0b0f16; display: block; }
  .hero-info { padding: 14px 18px; display: flex; flex-direction: column; gap: 10px; }
  .title-row { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
  .title-row a { color: var(--text); text-decoration: none; font-size: 20px; font-weight: 700; }
  .title-row a:hover { color: var(--accent); text-decoration: underline; }
  .meta { font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px; }
  .ext-links { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .ext-link { font-size: 12px; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--card-alt); color: #9ecbff; text-decoration: none; font-weight: 600; display: inline-flex; align-items: center; gap: 5px; }
  .ext-link:hover { border-color: var(--accent); color: #fff; }
  .ext-link.steam-primary { background: linear-gradient(135deg, #1b9cfc 0%, #1a73e8 100%); border-color: #66c0f4; color: #ffffff; font-size: 14px; font-weight: 800; padding: 8px 16px; border-radius: 7px; box-shadow: 0 3px 12px rgba(27,156,252,0.35); }
  .ext-link.steam-primary:hover { filter: brightness(1.12); color: #ffffff; }
  .ext-link.yt { color: #ff8b85; }
  .body { padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; }
  .badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #223044; color: #c5d4e8; }
  .badge.ai { background: rgba(248,81,73,0.18); color: #ff8b85; border: 1px solid rgba(248,81,73,0.4); }
  .badge.demo { background: rgba(63,185,80,0.18); color: #7ee787; }
  .ai-box { font-size: 12px; padding: 9px 12px; border-radius: 6px; background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.35); color: #ffb3ae; }
  .desc { font-size: 14px; line-height: 1.5; color: #d0dbe8; }
  .shots { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .shots img { width: 100%; aspect-ratio: 16/9; object-fit: cover; border-radius: 6px; border: 1px solid var(--border); display: block; }
  .forensics { font-size: 12px; color: var(--muted); display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; padding-top: 10px; border-top: 1px solid var(--border); }
  .forensics div strong { color: var(--text); display: block; font-size: 13px; margin-top: 2px; }
  .panel { margin-top: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; display: flex; flex-direction: column; gap: 12px; }
  .actions { display: grid; grid-template-columns: 1fr 1fr 1fr auto; gap: 10px; }
  .btn { padding: 12px 16px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-alt); color: var(--text); font-size: 14px; font-weight: 700; cursor: pointer; }
  .btn-earnest { background: rgba(63,185,80,0.22); border-color: var(--good); color: #9cf2a6; }
  .btn-borderline { background: rgba(210,153,34,0.22); border-color: var(--warn); color: #f6ce74; }
  .btn-reject { background: rgba(248,81,73,0.22); border-color: var(--bad); color: #ffa09a; }
  .btn:disabled { opacity: 0.35; filter: grayscale(0.85); cursor: not-allowed; }
  .reason-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .reason-btn { font-size: 12px; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(248,81,73,0.38); background: rgba(248,81,73,0.08); color: #ffb3ae; cursor: pointer; font-weight: 600; }
  .reason-btn.selected { background: rgba(248,81,73,0.38); border-color: #ff6b63; color: #fff; }
  .form-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .form-row textarea { flex: 1; min-height: 54px; resize: vertical; font-family: inherit; }
  .toast { position: fixed; bottom: 18px; right: 20px; background: #1d293a; border: 1px solid var(--accent); color: var(--text); padding: 10px 16px; border-radius: 8px; font-size: 13px; display: none; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:12px;">
    <h1>SteamSieve Blind Reviewer</h1>
    <span class="pill-blind">ZERO HUMAN LABELS · ZERO MODEL SCORES</span>
  </div>
  <div id="blind-status" style="font-size:13px;color:var(--muted);">Loading...</div>
</header>

<main>
  <div class="bar">
    <label style="font-size:13px;color:var(--muted);">Reviewer:</label>
    <input type="text" id="reviewer-name" value="ai-browser" onchange="skipped.clear(); loadNext();" style="width:120px;" />
    <label style="font-size:13px;color:var(--muted);">Model:</label>
    <input type="text" id="ai-model-name" placeholder="e.g. Gemini 4 Neon" style="width:160px;" />
    <label style="font-size:13px;color:var(--muted);">Effort:</label>
    <select id="ai-reasoning-effort">
      <option value="">(unspecified)</option>
      <option value="low">low</option>
      <option value="medium">medium</option>
      <option value="high">high</option>
      <option value="max">max</option>
    </select>
    <label style="font-size:13px;color:var(--muted);">Scope:</label>
    <select id="scope-select" onchange="skipped.clear(); loadNext();">
      <option value="human_labeled">Human-Labeled Games (Audit Overlap)</option>
      <option value="unlabeled">Unlabeled Games (Parallel Blind)</option>
      <option value="all">All Games</option>
    </select>
  </div>

  <div id="blind-card"></div>

  <div class="panel" id="blind-panel">
    <div class="reason-bar" id="blind-reasons">
      <span style="font-size:12px;color:var(--muted);">Reject / Borderline reasons (multi-select):</span>
      <button class="reason-btn" data-reason="asset_flip" onclick="toggleR('asset_flip')">Asset Flip</button>
      <button class="reason-btn" data-reason="idle_farm" onclick="toggleR('idle_farm')">Idle / Drop Farm</button>
      <button class="reason-btn" data-reason="cash_grab" onclick="toggleR('cash_grab')">Cash Grab</button>
      <button class="reason-btn" data-reason="ai_clone" onclick="toggleR('ai_clone')">AI Clone</button>
      <button class="reason-btn" data-reason="unrefined_ai_overuse" onclick="toggleR('unrefined_ai_overuse')">Unrefined AI Overuse</button>
      <button class="reason-btn" data-reason="low_effort_derivation" onclick="toggleR('low_effort_derivation')">Low Effort Derivation</button>
      <button class="reason-btn" data-reason="thin_prototype" onclick="toggleR('thin_prototype')">Thin / Hollow Prototype</button>
      <button class="reason-btn" data-reason="joke_or_test" onclick="toggleR('joke_or_test')">Joke / Test</button>
      <button class="reason-btn" data-reason="other" onclick="toggleR('other')">Other</button>
    </div>
    <div class="form-row">
      <label style="font-size:12px;color:var(--muted);">Confidence:
        <input type="number" id="ai-confidence" min="0" max="1" step="0.05" value="0.85" style="width:76px;margin-left:4px;" />
      </label>
      <textarea id="ai-rationale" placeholder="Independent rationale (what you observed on Steam, YouTube, Google, screenshots)..."></textarea>
    </div>
    <div class="actions">
      <button class="btn btn-earnest" onclick="submitAi('earnest')">Submit: Earnest</button>
      <button class="btn btn-borderline" id="blind-borderline-btn" onclick="submitAi('borderline')" disabled>Submit: Borderline</button>
      <button class="btn btn-reject" id="blind-reject-btn" onclick="submitAi('reject')" disabled>Submit: Reject</button>
      <button class="btn" onclick="skipBlind()">Skip</button>
    </div>
  </div>
</main>

<div class="toast" id="toast"></div>

<script>
let current = null;
let skipped = new Set();
let chosenReasons = new Set();

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtPct(v) { return v == null ? '—' : Math.round(v * 100) + '%'; }
function fmtHrs(v) { return v == null ? '—' : v.toFixed(1) + 'h'; }

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 2800);
}

function syncBlindBtns() {
  const hasR = chosenReasons.size > 0;
  const bb = document.getElementById('blind-borderline-btn');
  const rb = document.getElementById('blind-reject-btn');
  if (bb) bb.disabled = !hasR;
  if (rb) rb.disabled = !hasR;
}

function toggleR(r) {
  if (chosenReasons.has(r)) chosenReasons.delete(r);
  else chosenReasons.add(r);
  document.querySelectorAll('#blind-reasons .reason-btn').forEach(b => {
    b.classList.toggle('selected', chosenReasons.has(b.dataset.reason));
  });
  syncBlindBtns();
}

function clearR() {
  chosenReasons.clear();
  document.querySelectorAll('#blind-reasons .reason-btn').forEach(b => b.classList.remove('selected'));
  syncBlindBtns();
}

function renderBlindCard(g) {
  const price = g.is_free ? 'Free' : (g.price_usd != null ? '$' + g.price_usd.toFixed(2) : 'N/A');
  const shots = (g.screenshots || []).map(u => `<a href="${esc(u)}" target="_blank" rel="noopener"><img src="${esc(u)}" /></a>`).join('');
  const tags = (g.tags || []).map(t => `<span class="badge">${esc(t)}</span>`).join('');
  const ytUrl = 'https://www.youtube.com/results?search_query=' + encodeURIComponent(g.title + ' gameplay');
  const googleUrl = 'https://www.google.com/search?q=' + encodeURIComponent(g.title + ' steam game');
  const steamdbUrl = 'https://steamdb.info/app/' + encodeURIComponent(g.appid) + '/';
  return `
  <div class="card">
    <div class="hero">
      ${g.header_image ? `<img class="header-img" src="${esc(g.header_image)}" />` : '<div class="header-img"></div>'}
      <div class="hero-info">
        <div class="title-row">
          <a href="${esc(g.store_url)}" target="_blank" rel="noopener">${esc(g.title)}</a>
          <span style="font-weight:700;">${esc(price)}</span>
        </div>
        <div class="meta">
          <span>AppID: <strong>${esc(g.appid)}</strong></span>
          <span>Dev: <strong>${esc(g.developer || 'Unknown')}</strong></span>
          <span>Pub: <strong>${esc(g.publisher || 'Unknown')}</strong></span>
          <span>Rel: ${esc(g.release_date || 'Unknown')}</span>
        </div>
        <div class="ext-links">
          <a class="ext-link steam-primary" href="${esc(g.store_url)}" target="_blank" rel="noopener">Open Steam Page ↗</a>
          <a class="ext-link yt" href="${esc(ytUrl)}" target="_blank" rel="noopener">YouTube Gameplay</a>
          <a class="ext-link" href="${esc(googleUrl)}" target="_blank" rel="noopener">Google</a>
          <a class="ext-link" href="${esc(steamdbUrl)}" target="_blank" rel="noopener">SteamDB</a>
        </div>
        <div class="badges">
          ${g.ai_disclosed ? `<span class="badge ai">AI Disclosed</span>` : ''}
          ${g.has_demo ? `<span class="badge demo">Has Demo</span>` : ''}
          ${g.early_access ? `<span class="badge">Early Access</span>` : ''}
          ${tags}
        </div>
      </div>
    </div>
    <div class="body">
      ${g.ai_disclosed && g.ai_disclosure_text ? `<div class="ai-box"><strong>AI Disclosure:</strong> ${esc(g.ai_disclosure_text.slice(0, 320))}</div>` : ''}
      <div class="desc">${esc(g.short_description)}</div>
      ${shots ? `<div class="shots">${shots}</div>` : ''}
      <div class="forensics">
        <div>Reviews<strong>${g.total_reviews ?? '—'} (${fmtPct(g.positive_ratio)})</strong></div>
        <div>Pos. Med. Playtime<strong>${fmtHrs(g.pos_median_playtime_hrs)}</strong></div>
        <div>Free/Key Pos %<strong>${fmtPct(g.free_key_pos_ratio)}</strong></div>
        <div>Slop Keyword Neg %<strong>${fmtPct(g.slop_keyword_neg_ratio)}</strong></div>
        <div>Achievements / Langs<strong>${g.achievement_count} / ${g.language_count}</strong></div>
      </div>
    </div>
  </div>`;
}

async function loadNext() {
  const reviewer = document.getElementById('reviewer-name').value.trim() || 'ai-browser';
  const scope = document.getElementById('scope-select').value;
  let url = `/api/blind/next-item?reviewer=${encodeURIComponent(reviewer)}&scope=${encodeURIComponent(scope)}`;
  if (blindReleaseDate) url += `&release_date=${encodeURIComponent(blindReleaseDate)}`;
  if (blindAppids) url += `&appids=${encodeURIComponent(blindAppids)}`;
  if (skipped.size > 0) url += `&exclude=${encodeURIComponent(Array.from(skipped).join(','))}`;
  const res = await fetch(url);
  const data = await res.json();
  current = data.game;
  document.getElementById('blind-status').textContent = `Reviewer: ${data.reviewer} · Remaining in scope: ${data.remaining}`;
  clearR();
  document.getElementById('ai-rationale').value = '';
  if (!current) {
    document.getElementById('blind-card').innerHTML = '<div class="card" style="padding:24px;text-align:center;">All games in this scope have been reviewed!</div>';
    document.getElementById('blind-panel').classList.add('hidden');
  } else {
    document.getElementById('blind-card').innerHTML = renderBlindCard(current);
    document.getElementById('blind-panel').classList.remove('hidden');
  }
}

async function submitAi(label) {
  if (!current) return;
  const reviewer = document.getElementById('reviewer-name').value.trim() || 'ai-browser';
  const modelName = document.getElementById('ai-model-name').value.trim() || null;
  const reasoningEffort = document.getElementById('ai-reasoning-effort').value.trim() || null;
  const conf = parseFloat(document.getElementById('ai-confidence').value);
  const rationale = document.getElementById('ai-rationale').value.trim() || null;
  const reasons = label === 'earnest' ? [] : Array.from(chosenReasons);
  const res = await fetch('/api/ai-label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      item_id: current.item_id,
      label,
      reject_reasons: reasons,
      reviewer,
      model_name: modelName,
      reasoning_effort: reasoningEffort,
      confidence: Number.isFinite(conf) ? conf : null,
      rationale
    })
  });
  if (res.ok) {
    toast(`Saved AI review (${reviewer}) for "${current.title}": ${label}`);
    skipped.delete(current.item_id);
    await loadNext();
  } else {
    toast('Failed to submit AI review.');
  }
}

function skipBlind() {
  if (!current) return;
  skipped.add(current.item_id);
  loadNext();
}

const params = new URLSearchParams(window.location.search);
const blindReleaseDate = (params.get('date') || params.get('release_date') || '').trim();
const blindAppids = (params.get('appids') || '').trim();
if (params.get('reviewer')) document.getElementById('reviewer-name').value = params.get('reviewer');
if (params.get('model')) document.getElementById('ai-model-name').value = params.get('model');
if (params.get('effort')) document.getElementById('ai-reasoning-effort').value = params.get('effort').toLowerCase();
if (params.get('scope')) document.getElementById('scope-select').value = params.get('scope');
loadNext();
</script>
</body>
</html>
"""
