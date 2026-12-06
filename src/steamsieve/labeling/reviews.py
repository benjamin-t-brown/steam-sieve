"""Independent AI review workflow: blind review packets, AI review IO, and Human-vs-AI diff analytics."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from steamsieve.db import (
    EARNESTNESS_LABELS,
    REJECT_REASONS,
    format_reject_reasons,
    parse_reject_reasons,
    set_ai_review,
)

AI_EXPORT_FIELDS: tuple[str, ...] = (
    "appid",
    "reviewer",
    "model_name",
    "reasoning_effort",
    "label",
    "reject_reason",
    "confidence",
    "rationale",
    "title",
    "created_at",
)

REVIEW_RUBRIC = {
    "task": (
        "Independently classify each Steam game by EARNESTNESS / LEGITIMACY as a real game "
        "(a sieve, NOT a quality/scope leaderboard)."
    ),
    "labels": {
        "earnest": (
            "Any real, sincere attempt to build and sell a game for value — regardless of budget, "
            "team size, simplicity, weirdness, or roughness."
        ),
        "borderline": (
            "Murky gray-zone cases (rushed commercial/licensed cash-ins, ultra-thin novelty toys, "
            "ambiguous AI-heavy projects)."
        ),
        "reject": (
            "Asset flips / unmodified templates, cash grabs, AI-generated clones or zero-care AI "
            "listings, low-effort derivative knockoffs, joke/meme/test entries, and idle-drop / "
            "achievement-farm widgets."
        ),
    },
    "reject_reasons": list(REJECT_REASONS),
    "output_schema": {
        "appid": "int",
        "model_name": "str (human-readable model name, e.g. 'Gemini 4 Neon')",
        "reasoning_effort": "str (e.g. 'low', 'medium', 'high', 'max')",
        "label": "earnest | borderline | reject",
        "reject_reasons": "list[str] (empty for earnest; 0 or more from reject_reasons)",
        "confidence": "float in [0.0, 1.0]",
        "rationale": "concise 1-2 sentence independent justification",
    },
}

_LABEL_RANK = {"earnest": 2, "borderline": 1, "reject": 0}


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _jlist(val: str | None) -> list[Any]:
    if not val:
        return []
    try:
        out = json.loads(val)
        return out if isinstance(out, list) else []
    except Exception:
        return []


def _is_jsonl(path: Path) -> bool:
    return path.suffix.lower() in {".jsonl", ".ndjson"}


def build_blind_review_records(
    conn: sqlite3.Connection,
    scope: str = "human_labeled",
    reviewer: str = "ai",
    only_missing_ai: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build strictly blind game dossiers (ZERO human labels, ZERO model scores) for independent AI review."""
    where = ["i.platform = 'steam'"]
    params: list[Any] = []

    if scope == "human_labeled":
        where.append("e.item_id IS NOT NULL")
    elif scope == "unlabeled":
        where.append("e.item_id IS NULL")
    elif scope == "all":
        pass
    else:
        raise ValueError("scope must be one of: 'human_labeled', 'unlabeled', 'all'")

    if only_missing_ai:
        where.append("ar.item_id IS NULL")

    sql = f"""
    SELECT
        i.item_id, i.title, i.creator_name, i.publisher_name, i.release_date, i.release_ts,
        g.appid, g.is_free, g.price_cents, g.early_access,
        g.short_description, g.about_the_game,
        g.genres_json, g.tags_json, g.header_image, g.screenshots_json,
        g.has_demo, g.achievement_count, g.language_count,
        g.movie_count, g.screenshot_count,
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
    query_params: list[Any] = [reviewer, *params]
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        query_params.append(limit)

    rows = conn.execute(sql, query_params).fetchall()
    dossiers: list[dict[str, Any]] = []
    for r in rows:
        price_usd = (
            0.0
            if r["is_free"]
            else (round(r["price_cents"] / 100.0, 2) if r["price_cents"] is not None else None)
        )
        shots = [
            s.get("thumbnail") or s.get("full")
            for s in _jlist(r["screenshots_json"])[:4]
            if isinstance(s, dict)
        ]
        dossiers.append(
            {
                "appid": int(r["appid"]),
                "title": r["title"] or "",
                "developer": r["creator_name"] or "",
                "publisher": r["publisher_name"] or "",
                "release_date": r["release_date"] or "",
                "price_usd": price_usd,
                "is_free": bool(r["is_free"]),
                "early_access": bool(r["early_access"]),
                "genres": _jlist(r["genres_json"]),
                "tags": _jlist(r["tags_json"])[:10],
                "short_description": r["short_description"] or "",
                "about_excerpt": _strip_html(r["about_the_game"])[:600],
                "has_demo": bool(r["has_demo"]),
                "achievement_count": int(r["achievement_count"] or 0),
                "language_count": int(r["language_count"] or 0),
                "movie_count": int(r["movie_count"] or 0),
                "screenshot_count": int(r["screenshot_count"] or 0),
                "ai_disclosed": bool(r["ai_disclosed"]),
                "ai_disclosure_text": r["ai_disclosure_text"] or "",
                "review_stats": {
                    "total_reviews": r["total_reviews"],
                    "positive_ratio": (
                        round(float(r["positive_ratio"]), 3)
                        if r["positive_ratio"] is not None
                        else None
                    ),
                    "pos_median_playtime_hrs": (
                        round(float(r["pos_median_playtime_hrs"]), 2)
                        if r["pos_median_playtime_hrs"] is not None
                        else None
                    ),
                    "free_key_pos_ratio": (
                        round(float(r["free_key_pos_ratio"]), 3)
                        if r["free_key_pos_ratio"] is not None
                        else None
                    ),
                    "slop_keyword_neg_ratio": (
                        round(float(r["slop_keyword_neg_ratio"]), 3)
                        if r["slop_keyword_neg_ratio"] is not None
                        else None
                    ),
                },
                "store_url": f"https://store.steampowered.com/app/{r['appid']}/",
                "header_image": r["header_image"],
                "screenshots": shots,
            }
        )
    return dossiers


def export_blind_review_packet(
    conn: sqlite3.Connection,
    out_path: Path,
    scope: str = "human_labeled",
    reviewer: str = "ai",
    only_missing_ai: bool = True,
    limit: int | None = None,
) -> int:
    """Export a strictly blind review packet (.json or .jsonl) for an independent AI reviewer."""
    records = build_blind_review_records(
        conn,
        scope=scope,
        reviewer=reviewer,
        only_missing_ai=only_missing_ai,
        limit=limit,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_jsonl(out_path):
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        payload = {
            "rubric": REVIEW_RUBRIC,
            "scope": scope,
            "reviewer": reviewer,
            "count": len(records),
            "games": records,
        }
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    return len(records)


def export_ai_reviews_to_file(
    conn: sqlite3.Connection,
    out_path: Path,
    reviewer: str | None = None,
) -> int:
    """Export AI reviews to deterministic CSV or JSONL."""
    where = ""
    params: list[Any] = []
    if reviewer:
        where = "WHERE ar.reviewer = ?"
        params.append(reviewer)

    rows = conn.execute(
        f"""
        SELECT
            g.appid, ar.reviewer, ar.model_name, ar.reasoning_effort,
            ar.label, ar.reject_reason,
            ar.confidence, ar.rationale, i.title, ar.created_at
        FROM ai_reviews ar
        JOIN steam_games g ON g.item_id = ar.item_id
        JOIN items i ON i.item_id = ar.item_id
        {where}
        ORDER BY g.appid ASC, ar.reviewer ASC
        """,
        params,
    ).fetchall()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_jsonl(out_path):
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                reasons = parse_reject_reasons(r["reject_reason"], strict=False)
                payload = {
                    "appid": int(r["appid"]),
                    "reviewer": r["reviewer"],
                    "model_name": r["model_name"],
                    "reasoning_effort": r["reasoning_effort"],
                    "label": r["label"],
                    "reject_reason": r["reject_reason"] or None,
                    "reject_reasons": reasons,
                    "confidence": r["confidence"],
                    "rationale": r["rationale"],
                    "title": r["title"] or "",
                    "created_at": r["created_at"] or "",
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(AI_EXPORT_FIELDS))
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "appid": int(r["appid"]),
                        "reviewer": r["reviewer"],
                        "model_name": r["model_name"] or "",
                        "reasoning_effort": r["reasoning_effort"] or "",
                        "label": r["label"],
                        "reject_reason": r["reject_reason"] or "",
                        "confidence": "" if r["confidence"] is None else r["confidence"],
                        "rationale": r["rationale"] or "",
                        "title": r["title"] or "",
                        "created_at": r["created_at"] or "",
                    }
                )
    return len(rows)


def _normalize_ai_row(
    row: dict[str, Any],
    default_reviewer: str,
    default_model_name: str | None = None,
    default_reasoning_effort: str | None = None,
) -> dict[str, Any] | None:
    raw_id = str(row.get("appid") or "").strip()
    if not raw_id.isdigit():
        return None
    label = str(row.get("label") or "").strip().lower()
    if label not in EARNESTNESS_LABELS:
        return None
    raw_reasons: Any = row.get("reject_reasons")
    if raw_reasons is None or raw_reasons == "":
        raw_reasons = row.get("reject_reason")
    try:
        norm_reason = format_reject_reasons(raw_reasons, strict=True)
    except ValueError:
        return None

    conf_raw = row.get("confidence")
    confidence: float | None = None
    if conf_raw is not None and str(conf_raw).strip() != "":
        try:
            confidence = float(conf_raw)
        except Exception:
            return None

    reviewer = str(row.get("reviewer") or "").strip() or default_reviewer
    model_name = (
        str(row.get("model_name") or row.get("model") or "").strip() or default_model_name
    )
    reasoning_effort = (
        str(row.get("reasoning_effort") or row.get("effort") or "").strip().lower()
        or (default_reasoning_effort.strip().lower() if default_reasoning_effort else None)
    )
    rationale = str(row.get("rationale") or row.get("notes") or "").strip() or None
    return {
        "appid": int(raw_id),
        "reviewer": reviewer,
        "model_name": model_name,
        "reasoning_effort": reasoning_effort,
        "label": label,
        "reject_reason": norm_reason,
        "confidence": confidence,
        "rationale": rationale,
    }


def import_ai_reviews_from_file(
    conn: sqlite3.Connection,
    in_path: Path,
    default_reviewer: str = "ai",
    default_model_name: str | None = None,
    default_reasoning_effort: str | None = None,
) -> dict[str, int]:
    """Import AI reviews from CSV, JSONL, or JSON array/object into ai_reviews."""
    raw_rows: list[dict[str, Any]] = []
    invalid = 0
    suffix = in_path.suffix.lower()

    if suffix in {".jsonl", ".ndjson"}:
        with in_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        raw_rows.append(obj)
                    else:
                        invalid += 1
                except Exception:
                    invalid += 1
    elif suffix == ".json":
        with in_path.open("r", encoding="utf-8-sig") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            raw_rows = [r for r in obj if isinstance(r, dict)]
        elif isinstance(obj, dict):
            candidates = obj.get("reviews") or obj.get("games") or []
            raw_rows = [r for r in candidates if isinstance(r, dict)]
        else:
            invalid += 1
    else:
        with in_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                raw_id = str(r.get("appid") or "").strip()
                if not raw_id or raw_id.startswith("#"):
                    continue
                raw_rows.append(r)

    existing_games = {
        int(r[0]) for r in conn.execute("SELECT appid FROM steam_games").fetchall()
    }
    imported = 0
    skipped_missing = 0

    for raw in raw_rows:
        norm = _normalize_ai_row(
            raw,
            default_reviewer=default_reviewer,
            default_model_name=default_model_name,
            default_reasoning_effort=default_reasoning_effort,
        )
        if norm is None:
            invalid += 1
            continue
        if norm["appid"] not in existing_games:
            skipped_missing += 1
            continue
        set_ai_review(
            conn,
            f"steam:{norm['appid']}",
            norm["label"],
            reject_reason=norm["reject_reason"],
            reviewer=norm["reviewer"],
            model_name=norm["model_name"],
            reasoning_effort=norm["reasoning_effort"],
            confidence=norm["confidence"],
            rationale=norm["rationale"],
        )
        imported += 1

    return {
        "imported": imported,
        "skipped_missing": skipped_missing,
        "invalid": invalid,
    }


def list_ai_reviewers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT
            reviewer,
            COUNT(*) AS count,
            MAX(model_name) AS model_name,
            MAX(reasoning_effort) AS reasoning_effort,
            MAX(created_at) AS last_updated
        FROM ai_reviews
        GROUP BY reviewer
        ORDER BY last_updated DESC, reviewer ASC
        """
    ).fetchall()
    return [
        {
            "reviewer": r["reviewer"],
            "count": int(r["count"]),
            "model_name": r["model_name"],
            "reasoning_effort": r["reasoning_effort"],
            "last_updated": r["last_updated"],
        }
        for r in rows
    ]


def _cohen_kappa(matrix: dict[str, dict[str, int]]) -> float | None:
    total = sum(matrix[h][a] for h in EARNESTNESS_LABELS for a in EARNESTNESS_LABELS)
    if total == 0:
        return None
    po = sum(matrix[lbl][lbl] for lbl in EARNESTNESS_LABELS) / total
    pe = 0.0
    for lbl in EARNESTNESS_LABELS:
        row_sum = sum(matrix[lbl][a] for a in EARNESTNESS_LABELS)
        col_sum = sum(matrix[h][lbl] for h in EARNESTNESS_LABELS)
        pe += (row_sum / total) * (col_sum / total)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_human_ai_diff(
    conn: sqlite3.Connection,
    reviewer: str | None = None,
) -> dict[str, Any]:
    """Compare human earnestness_labels against an AI reviewer's independent ai_reviews."""
    reviewers = list_ai_reviewers(conn)
    selected_reviewer = reviewer
    if not selected_reviewer and reviewers:
        selected_reviewer = reviewers[0]["reviewer"]

    matrix: dict[str, dict[str, int]] = {
        h: {a: 0 for a in EARNESTNESS_LABELS} for h in EARNESTNESS_LABELS
    }

    if not selected_reviewer:
        human_total = int(
            conn.execute("SELECT COUNT(*) FROM earnestness_labels").fetchone()[0]
        )
        return {
            "reviewer": None,
            "available_reviewers": [],
            "overlap_count": 0,
            "human_only_count": human_total,
            "ai_only_count": 0,
            "exact_agreement_count": 0,
            "exact_agreement_rate": None,
            "major_flip_count": 0,
            "human_stricter_count": 0,
            "ai_stricter_count": 0,
            "cohen_kappa": None,
            "confusion_matrix": matrix,
            "items": [],
        }

    human_only = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM earnestness_labels e
            LEFT JOIN ai_reviews ar ON ar.item_id = e.item_id AND ar.reviewer = ?
            WHERE ar.item_id IS NULL
            """,
            (selected_reviewer,),
        ).fetchone()[0]
    )
    ai_only = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM ai_reviews ar
            LEFT JOIN earnestness_labels e ON e.item_id = ar.item_id
            WHERE ar.reviewer = ? AND e.item_id IS NULL
            """,
            (selected_reviewer,),
        ).fetchone()[0]
    )

    rows = conn.execute(
        """
        SELECT
            i.item_id, i.title, i.publisher_name, i.creator_name, i.release_date,
            g.appid, g.header_image, g.ai_disclosed,
            e.label AS human_label, e.reject_reason AS human_reason,
            e.needs_revisit AS human_needs_revisit,
            e.source AS human_source, e.notes AS human_notes,
            ar.label AS ai_label, ar.reject_reason AS ai_reason,
            ar.model_name AS ai_model_name, ar.reasoning_effort AS ai_reasoning_effort,
            ar.confidence AS ai_confidence, ar.rationale AS ai_rationale,
            p.p_earnest, p.p_earnest_cold, p.verdict
        FROM earnestness_labels e
        JOIN ai_reviews ar ON ar.item_id = e.item_id AND ar.reviewer = ?
        JOIN items i ON i.item_id = e.item_id
        JOIN steam_games g ON g.item_id = e.item_id
        LEFT JOIN predictions p ON p.item_id = e.item_id
        """,
        (selected_reviewer,),
    ).fetchall()

    items: list[dict[str, Any]] = []
    exact_agree = 0
    major_flips = 0
    human_stricter = 0
    ai_stricter = 0

    for r in rows:
        h_lbl = r["human_label"]
        a_lbl = r["ai_label"]
        matrix[h_lbl][a_lbl] += 1

        agree = h_lbl == a_lbl
        rank_diff = _LABEL_RANK[a_lbl] - _LABEL_RANK[h_lbl]  # >0 => human is stricter
        is_major_flip = abs(rank_diff) == 2

        if agree:
            exact_agree += 1
            diff_kind = "agree"
        else:
            if is_major_flip:
                major_flips += 1
            if rank_diff > 0:
                human_stricter += 1
                diff_kind = "human_stricter"
            else:
                ai_stricter += 1
                diff_kind = "ai_stricter"

        items.append(
            {
                "item_id": r["item_id"],
                "appid": int(r["appid"]),
                "title": r["title"] or r["item_id"],
                "publisher": r["publisher_name"] or "",
                "developer": r["creator_name"] or "",
                "release_date": r["release_date"] or "",
                "header_image": r["header_image"],
                "ai_disclosed": bool(r["ai_disclosed"]),
                "store_url": f"https://store.steampowered.com/app/{r['appid']}/",
                "human_label": h_lbl,
                "human_reasons": parse_reject_reasons(r["human_reason"], strict=False),
                "human_needs_revisit": bool(r["human_needs_revisit"]),
                "human_source": r["human_source"],
                "human_notes": r["human_notes"],
                "ai_label": a_lbl,
                "ai_reasons": parse_reject_reasons(r["ai_reason"], strict=False),
                "ai_model_name": r["ai_model_name"],
                "ai_reasoning_effort": r["ai_reasoning_effort"],
                "ai_confidence": r["ai_confidence"],
                "ai_rationale": r["ai_rationale"],
                "p_earnest": r["p_earnest"],
                "p_earnest_cold": r["p_earnest_cold"],
                "verdict": r["verdict"],
                "agree": agree,
                "is_major_flip": is_major_flip,
                "diff_kind": diff_kind,
                "severity": abs(rank_diff),
            }
        )

    # Sort: major flips first, then soft disagreements, then agreements
    items.sort(key=lambda x: (-x["severity"], x["title"].lower()))
    overlap = len(items)

    rev_meta = next((r for r in reviewers if r["reviewer"] == selected_reviewer), {})
    return {
        "reviewer": selected_reviewer,
        "model_name": rev_meta.get("model_name"),
        "reasoning_effort": rev_meta.get("reasoning_effort"),
        "available_reviewers": reviewers,
        "overlap_count": overlap,
        "human_only_count": human_only,
        "ai_only_count": ai_only,
        "exact_agreement_count": exact_agree,
        "exact_agreement_rate": (float(exact_agree / overlap) if overlap > 0 else None),
        "major_flip_count": major_flips,
        "human_stricter_count": human_stricter,
        "ai_stricter_count": ai_stricter,
        "cohen_kappa": _cohen_kappa(matrix),
        "confusion_matrix": matrix,
        "items": items,
    }


def compare_ai_reviewers(
    conn: sqlite3.Connection,
    reviewer_a: str,
    reviewer_b: str,
) -> dict[str, Any]:
    """Compare two AI reviewers side-by-side (and against human labels) on their shared games."""
    diff_a = compute_human_ai_diff(conn, reviewer=reviewer_a)
    diff_b = compute_human_ai_diff(conn, reviewer=reviewer_b)

    rows = conn.execute(
        """
        SELECT
            i.item_id, g.appid, i.title,
            e.label AS human_label, e.reject_reason AS human_reason,
            a.label AS a_label, a.reject_reason AS a_reason, a.rationale AS a_rationale,
            b.label AS b_label, b.reject_reason AS b_reason, b.rationale AS b_rationale
        FROM ai_reviews a
        JOIN ai_reviews b ON b.item_id = a.item_id AND b.reviewer = ?
        JOIN items i ON i.item_id = a.item_id
        JOIN steam_games g ON g.item_id = a.item_id
        LEFT JOIN earnestness_labels e ON e.item_id = a.item_id
        WHERE a.reviewer = ?
        ORDER BY i.title ASC
        """,
        (reviewer_b, reviewer_a),
    ).fetchall()

    matrix: dict[str, dict[str, int]] = {
        x: {y: 0 for y in EARNESTNESS_LABELS} for x in EARNESTNESS_LABELS
    }
    shifts: list[dict[str, Any]] = []
    agree_ab = 0
    b_closer_to_human = 0
    a_closer_to_human = 0

    for r in rows:
        al = r["a_label"]
        bl = r["b_label"]
        hl = r["human_label"]
        matrix[al][bl] += 1
        if al == bl:
            agree_ab += 1
            continue

        closer: str | None = None
        if hl is not None:
            da = abs(_LABEL_RANK[al] - _LABEL_RANK[hl])
            db = abs(_LABEL_RANK[bl] - _LABEL_RANK[hl])
            if db < da:
                b_closer_to_human += 1
                closer = reviewer_b
            elif da < db:
                a_closer_to_human += 1
                closer = reviewer_a

        shifts.append(
            {
                "item_id": r["item_id"],
                "appid": int(r["appid"]),
                "title": r["title"] or r["item_id"],
                "human_label": hl,
                "human_reasons": parse_reject_reasons(r["human_reason"], strict=False),
                "a_label": al,
                "a_reasons": parse_reject_reasons(r["a_reason"], strict=False),
                "a_rationale": r["a_rationale"],
                "b_label": bl,
                "b_reasons": parse_reject_reasons(r["b_reason"], strict=False),
                "b_rationale": r["b_rationale"],
                "closer_to_human": closer,
                "severity": abs(_LABEL_RANK[al] - _LABEL_RANK[bl]),
            }
        )

    shifts.sort(key=lambda x: (-x["severity"], x["title"].lower()))
    shared = len(rows)
    return {
        "reviewer_a": reviewer_a,
        "reviewer_b": reviewer_b,
        "diff_a": diff_a,
        "diff_b": diff_b,
        "shared_count": shared,
        "ab_agreement_count": agree_ab,
        "ab_agreement_rate": float(agree_ab / shared) if shared > 0 else None,
        "ab_cohen_kappa": _cohen_kappa(matrix),
        "ab_matrix": matrix,
        "b_closer_to_human": b_closer_to_human,
        "a_closer_to_human": a_closer_to_human,
        "shifts": shifts,
    }
