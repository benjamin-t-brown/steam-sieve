"""Portable plain-text CSV/JSONL export and import for human earnestness labels."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

from steamsieve.db import (
    EARNESTNESS_LABELS,
    LEGACY_TIER_TO_EARNESTNESS,
    format_reject_reasons,
    parse_reject_reasons,
    set_earnestness_label,
)
from steamsieve.sources.steam import ingest_appids

EXPORT_FIELDS: tuple[str, ...] = (
    "appid",
    "label",
    "reject_reason",
    "needs_revisit",
    "source",
    "title",
    "notes",
    "created_at",
)


def _is_jsonl(path: Path) -> bool:
    return path.suffix.lower() in {".jsonl", ".ndjson"}


def fetch_exportable_labels(
    conn: sqlite3.Connection,
    manual_only: bool = False,
) -> list[dict[str, Any]]:
    """Fetch earnestness labels joined with Steam AppID and title in deterministic AppID order."""
    where = ""
    params: list[Any] = []
    if manual_only:
        where = "WHERE e.source NOT IN ('seed_csv', 'legacy_anchor')"

    rows = conn.execute(
        f"""
        SELECT
            g.appid,
            e.label,
            e.reject_reason,
            e.needs_revisit,
            e.source,
            i.title,
            e.notes,
            e.created_at
        FROM earnestness_labels e
        JOIN steam_games g ON g.item_id = e.item_id
        JOIN items i ON i.item_id = e.item_id
        {where}
        ORDER BY g.appid ASC
        """,
        params,
    ).fetchall()

    return [
        {
            "appid": int(r["appid"]),
            "label": r["label"],
            "reject_reason": r["reject_reason"] or "",
            "needs_revisit": bool(r["needs_revisit"]),
            "source": r["source"] or "manual",
            "title": r["title"] or "",
            "notes": r["notes"] or "",
            "created_at": r["created_at"] or "",
        }
        for r in rows
    ]


def export_labels_to_file(
    conn: sqlite3.Connection,
    out_path: Path,
    manual_only: bool = False,
) -> int:
    """Export earnestness labels to CSV or JSONL (inferred from file extension)."""
    records = fetch_exportable_labels(conn, manual_only=manual_only)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if _is_jsonl(out_path):
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                reasons = parse_reject_reasons(rec["reject_reason"], strict=False)
                payload = {
                    **rec,
                    "reject_reason": rec["reject_reason"] or None,
                    "reject_reasons": reasons,
                    "notes": rec["notes"] or None,
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(EXPORT_FIELDS))
            writer.writeheader()
            for rec in records:
                writer.writerow(
                    {
                        **rec,
                        "needs_revisit": "1" if rec["needs_revisit"] else "0",
                    }
                )

    return len(records)


def _parse_label_records(in_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Parse CSV or JSONL label file into normalized dicts. Returns (records, invalid_count)."""
    parsed: list[dict[str, Any]] = []
    invalid = 0

    if _is_jsonl(in_path):
        with in_path.open("r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    invalid += 1
                    continue
                if not isinstance(row, dict):
                    invalid += 1
                    continue
                norm = _normalize_row(row)
                if norm is None:
                    invalid += 1
                else:
                    parsed.append(norm)
    else:
        with in_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_id = str(row.get("appid") or "").strip()
                if not raw_id or raw_id.startswith("#"):
                    continue
                norm = _normalize_row(row)
                if norm is None:
                    invalid += 1
                else:
                    parsed.append(norm)

    return parsed, invalid


def _normalize_row(row: dict[str, Any]) -> dict[str, Any] | None:
    raw_id = str(row.get("appid") or "").strip()
    if not raw_id.isdigit():
        return None
    appid = int(raw_id)

    raw_label = str(row.get("label") or "").strip().lower()
    if not raw_label and row.get("tier"):
        raw_tier = str(row.get("tier") or "").strip().lower()
        raw_label = LEGACY_TIER_TO_EARNESTNESS.get(raw_tier, "")

    if raw_label not in EARNESTNESS_LABELS:
        return None

    raw_reasons_input: Any = row.get("reject_reasons")
    if raw_reasons_input is None or raw_reasons_input == "":
        raw_reasons_input = row.get("reject_reason")
    try:
        norm_reason = format_reject_reasons(raw_reasons_input, strict=True)
    except ValueError:
        return None

    raw_revisit = row.get("needs_revisit")
    if isinstance(raw_revisit, bool):
        needs_revisit = raw_revisit
    else:
        needs_revisit = str(raw_revisit or "").strip().lower() in {"1", "true", "yes", "y"}

    source = str(row.get("source") or "").strip() or None
    notes = str(row.get("notes") or "").strip() or None

    return {
        "appid": appid,
        "label": raw_label,
        "reject_reason": norm_reason,
        "needs_revisit": needs_revisit,
        "source": source,
        "notes": notes,
    }


def import_labels_from_file(
    conn: sqlite3.Connection,
    in_path: Path,
    ingest_missing: bool = False,
    overwrite: bool = True,
    default_source: str = "import",
    on_progress: Callable[[int, int, int, str], None] | None = None,
) -> dict[str, int]:
    """Import earnestness labels from CSV or JSONL into SQLite."""
    records, invalid = _parse_label_records(in_path)
    if not records:
        return {
            "imported": 0,
            "skipped_existing": 0,
            "skipped_missing": 0,
            "invalid": invalid,
        }

    if ingest_missing:
        appids = [r["appid"] for r in records]
        ingest_appids(
            conn,
            appids,
            skip_existing=True,
            fetch_reviews=True,
            on_progress=on_progress,
        )

    existing_games = {
        int(r[0]) for r in conn.execute("SELECT appid FROM steam_games").fetchall()
    }
    existing_labels = {
        r[0] for r in conn.execute("SELECT item_id FROM earnestness_labels").fetchall()
    }

    imported = 0
    skipped_existing = 0
    skipped_missing = 0

    for rec in records:
        appid = rec["appid"]
        item_id = f"steam:{appid}"
        if appid not in existing_games:
            skipped_missing += 1
            continue
        if not overwrite and item_id in existing_labels:
            skipped_existing += 1
            continue
        set_earnestness_label(
            conn,
            item_id,
            rec["label"],
            reject_reason=rec["reject_reason"],
            needs_revisit=rec["needs_revisit"],
            source=rec["source"] or default_source,
            notes=rec["notes"],
        )
        imported += 1

    return {
        "imported": imported,
        "skipped_existing": skipped_existing,
        "skipped_missing": skipped_missing,
        "invalid": invalid,
    }
