"""Command-line interface for SteamSieve."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from steamsieve.config import DB_PATH
from steamsieve.db import (
    ANCHOR_TIER_SCORES,
    EARNESTNESS_LABELS,
    LEGACY_TIER_TO_EARNESTNESS,
    REJECT_REASONS,
    VERDICTS,
    db_session,
    format_reject_reasons,
    get_db_stats,
    init_db,
    set_ai_review,
    set_anchor_label,
    set_earnestness_label,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.labeling.io import export_labels_to_file, import_labels_from_file
from steamsieve.labeling.reviews import (
    compare_ai_reviewers,
    compute_human_ai_diff,
    export_ai_reviews_to_file,
    export_blind_review_packet,
    import_ai_reviews_from_file,
)
from steamsieve.labeling.web import create_app
from steamsieve.model.score import score_all_items
from steamsieve.model.train import (
    DEFAULT_FILTER_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEFAULT_PASS_THRESHOLD,
    evaluate_cv_models,
    train_earnestness_models,
)
from steamsieve.sources.steam import (
    SteamSource,
    ingest_appids,
    ingest_curator,
    ingest_publisher_profiles,
)

app = typer.Typer(help="SteamSieve: earnestness & legitimacy sieve for Steam listings.")
console = Console()


@app.command()
def init(db: Optional[Path] = typer.Option(None, help="Path to SQLite database.")) -> None:
    """Initialize the local SQLite database and data directories."""
    target = init_db(db)
    console.print(f"[green]Initialized SteamSieve database at[/green] {target}")


@app.command()
def status(db: Optional[Path] = typer.Option(None, help="Path to SQLite database.")) -> None:
    """Show database counts and model status."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        stats = get_db_stats(conn)

    table = Table(title=f"SteamSieve Status ({target})")
    table.add_column("Table", style="cyan")
    table.add_column("Rows", justify="right", style="bold")
    for k, v in stats.items():
        table.add_row(k, str(v))
    console.print(table)
    console.print(
        f"Model file: {'[green]present[/green]' if DEFAULT_MODEL_PATH.exists() else '[yellow]not trained yet[/yellow]'} ({DEFAULT_MODEL_PATH})"
    )


@app.command()
def ingest(
    appids: list[int] = typer.Argument(..., help="One or more Steam AppIDs to ingest."),
    force: bool = typer.Option(False, help="Re-fetch games already in the database."),
    no_reviews: bool = typer.Option(False, help="Skip review forensics fetch."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Ingest specific Steam AppIDs into the database."""
    target = init_db(db)
    with db_session(target) as conn:
        stats = ingest_appids(
            conn,
            appids,
            skip_existing=not force,
            fetch_reviews=not no_reviews,
            on_progress=lambda i, n, aid, msg: console.print(f"[{i}/{n}] {aid}: {msg}"),
        )
    console.print(
        f"[green]Done.[/green] Ingested={stats['ingested']}, Skipped={stats['skipped']}, Failed={stats['failed']}"
    )


@app.command("ingest-recent")
def ingest_recent(
    count: int = typer.Option(50, help="Number of newest Steam game releases to fetch."),
    include_established: int = typer.Option(
        20, help="Also fetch this many popular/established games for a balanced sample."
    ),
    force: bool = typer.Option(False, help="Re-fetch games already in the database."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Discover and ingest a balanced batch of recent and established Steam games."""
    target = init_db(db)
    with SteamSource() as src:
        console.print(f"Discovering {count} newest Steam releases...")
        recent_ids = src.discover_apps(limit=count, sort_by="Released_DESC")
        established_ids: list[int] = []
        if include_established > 0:
            console.print(f"Discovering {include_established} popular/established Steam games...")
            established_ids = src.discover_apps(
                limit=include_established, sort_by="_ASC", extra_filter="topsellers"
            )

        # Deduplicate preserving order
        combined = list(dict.fromkeys(recent_ids + established_ids))
        console.print(f"Ingesting {len(combined)} unique games...")
        with db_session(target) as conn:
            stats = ingest_appids(
                conn,
                combined,
                source=src,
                skip_existing=not force,
                fetch_reviews=True,
                on_progress=lambda i, n, aid, msg: console.print(f"[{i}/{n}] {aid}: {msg}"),
            )
    console.print(
        f"[green]Done.[/green] Ingested={stats['ingested']}, Skipped={stats['skipped']}, Failed={stats['failed']}"
    )


@app.command("ingest-date")
def ingest_date(
    date: str = typer.Argument(..., help="Target release date in YYYY-MM-DD (UTC), e.g. 2026-11-15."),
    limit: Optional[int] = typer.Option(None, help="Optional max number of games to pull from that date."),
    force: bool = typer.Option(False, help="Re-fetch games already in the database."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Discover and ingest Steam games released on a specific historical date (for out-of-sample backtests)."""
    target = init_db(db)
    with SteamSource() as src:
        console.print(f"Searching Steam releases for {date}...")
        appids = src.discover_apps_by_date(date, limit=limit)
        if not appids:
            console.print(f"[yellow]No Steam games found for release date {date}.[/yellow]")
            raise typer.Exit(1)
        console.print(f"Found {len(appids)} games released on {date}. Ingesting...")
        with db_session(target) as conn:
            stats = ingest_appids(
                conn,
                appids,
                source=src,
                skip_existing=not force,
                fetch_reviews=True,
                on_progress=lambda i, n, aid, msg: console.print(f"[{i}/{n}] {aid}: {msg}"),
            )
    console.print(
        f"[green]Done ({date}).[/green] Ingested={stats['ingested']}, Skipped={stats['skipped']}, Failed={stats['failed']}"
    )


@app.command("backtest-date")
def backtest_date(
    date: str = typer.Argument(..., help="Target release date in YYYY-MM-DD (UTC), e.g. 2026-11-15."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Measure model PASS/REVIEW/FILTER accuracy against human labels for a specific release date."""
    from datetime import datetime, timezone

    dt = datetime.strptime(date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    day_start = int(dt.timestamp())
    day_end = day_start + 86400

    target = db or DB_PATH
    with db_session(target) as conn:
        rows = conn.execute(
            """
            SELECT g.appid, i.title, i.release_date,
                   p.p_earnest, p.p_earnest_cold, p.verdict,
                   e.label AS human_label, e.reject_reason
            FROM items i
            JOIN steam_games g ON g.item_id = i.item_id
            LEFT JOIN predictions p ON p.item_id = i.item_id
            LEFT JOIN earnestness_labels e ON e.item_id = i.item_id
            WHERE i.release_ts >= ? AND i.release_ts < ?
            ORDER BY COALESCE(p.p_earnest, -1) DESC, i.title ASC
            """,
            (day_start, day_end),
        ).fetchall()

    if not rows:
        console.print(f"[yellow]No games in DB for {date}. Run `steamsieve ingest-date {date}` first.[/yellow]")
        raise typer.Exit(1)

    total = len(rows)
    scored = [r for r in rows if r["verdict"] is not None]
    labeled = [r for r in scored if r["human_label"] is not None]
    console.print(
        f"[bold]Backtest for {date}[/bold] — Total={total} | Scored={len(scored)} | Human-checked={len(labeled)}"
    )

    v_counts = {v: sum(1 for r in scored if r["verdict"] == v) for v in VERDICTS}
    console.print(
        f"Model Verdicts: [green]PASS={v_counts['PASS']}[/green] | "
        f"[yellow]REVIEW={v_counts['REVIEW']}[/yellow] | "
        f"[red]FILTER={v_counts['FILTER']}[/red]"
    )

    if labeled:
        mtable = Table(title=f"Model Verdict vs. Human Reality ({date}, n={len(labeled)} checked)")
        mtable.add_column("Model \\ Human", style="cyan")
        mtable.add_column("Earnest", justify="right", style="green")
        mtable.add_column("Borderline", justify="right", style="yellow")
        mtable.add_column("Reject", justify="right", style="red")
        for v in VERDICTS:
            sub = [r for r in labeled if r["verdict"] == v]
            mtable.add_row(
                v,
                str(sum(1 for r in sub if r["human_label"] == "earnest")),
                str(sum(1 for r in sub if r["human_label"] == "borderline")),
                str(sum(1 for r in sub if r["human_label"] == "reject")),
            )
        console.print(mtable)

        earnest_rows = [r for r in labeled if r["human_label"] == "earnest"]
        reject_rows = [r for r in labeled if r["human_label"] == "reject"]
        if earnest_rows:
            false_hides = sum(1 for r in earnest_rows if r["verdict"] == "FILTER")
            console.print(
                f"Earnest protection: {len(earnest_rows) - false_hides}/{len(earnest_rows)} kept "
                f"(false-hidden={false_hides}/{len(earnest_rows)} = {false_hides/len(earnest_rows):.1%})"
            )
        if reject_rows:
            caught = sum(1 for r in reject_rows if r["verdict"] == "FILTER")
            flagged = sum(1 for r in reject_rows if r["verdict"] in ("FILTER", "REVIEW"))
            console.print(
                f"Slop catch rate: {caught}/{len(reject_rows)} auto-filtered ({caught/len(reject_rows):.1%}) | "
                f"{flagged}/{len(reject_rows)} filtered or flagged ({flagged/len(reject_rows):.1%})"
            )


@app.command("fetch-publishers")
def fetch_publishers_cmd(
    force: bool = typer.Option(False, help="Re-fetch publishers already cached in publisher_profiles."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Fetch and cache live Steam catalog velocity and title-template stats for all publishers in the DB."""
    target = init_db(db)
    with db_session(target) as conn:
        stats = ingest_publisher_profiles(
            conn,
            skip_existing=not force,
            on_progress=lambda i, n, pub, msg: (
                console.print(f"[{i}/{n}] {pub}: {msg}")
                if (i == n or i % 15 == 0 or "burst90=" in msg and not msg.endswith("burst90=1 tmpl=0%"))
                else None
            ),
        )
    console.print(
        f"[green]Publisher profiles updated.[/green] "
        f"Fetched={stats['fetched']}, Skipped={stats['skipped']}, Failed={stats['failed']}"
    )


@app.command("ingest-curator")
def ingest_curator_cmd(
    curator_id: str = typer.Argument(..., help="Steam Curator numeric ID."),
    name: str = typer.Option(..., help="Human-readable curator name."),
    weight: float = typer.Option(1.0, help="Trust weight for this curator."),
    max_items: int = typer.Option(200, help="Max recommendations to pull."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Import recommendations from a trusted Steam Curator."""
    target = init_db(db)
    with db_session(target) as conn:
        n = ingest_curator(conn, curator_id=curator_id, name=name, trust_weight=weight, max_items=max_items)
    console.print(f"[green]Imported {n} recommendations for curator '{name}' ({curator_id}).[/green]")


@app.command()
def extract(
    backend: str = typer.Option(
        "auto", help="Embedding backend: 'auto' (neural if installed, else fast), 'neural', or 'fast'."
    ),
    no_images: bool = typer.Option(False, help="Skip downloading and embedding screenshots/capsules."),
    force: bool = typer.Option(False, help="Recompute embeddings even if already cached for the active model."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Extract text/image embeddings, cross-catalog similarity, and tabular features."""
    target = init_db(db)
    with db_session(target) as conn:
        n = extract_all_features(
            conn,
            backend=backend,
            download_images=not no_images,
            force_reembed=force,
            on_progress=lambda i, total, iid: (
                console.print(f"Processed visuals [{i}/{total}] {iid}")
                if (i == total or i % 10 == 0)
                else None
            ),
        )
    console.print(f"[green]Extracted features for {n} games.[/green]")


@app.command()
def label(
    appid: int = typer.Argument(..., help="Steam AppID to label."),
    verdict: str = typer.Argument(..., help="Earnestness label: earnest, borderline, or reject."),
    reason: Optional[list[str]] = typer.Option(
        None,
        help="Optional reject/borderline reason(s) (repeatable or comma-separated): "
        "asset_flip, cash_grab, ai_clone, unrefined_ai_overuse, low_effort_derivation, thin_prototype, joke_or_test, idle_farm, other.",
    ),
    revisit: bool = typer.Option(
        False, "--revisit", help="Flag this label as uncertain / revisit later."
    ),
    notes: Optional[str] = typer.Option(None, help="Optional notes."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Assign an earnestness label (earnest / borderline / reject) to a Steam game."""
    norm_verdict = verdict.strip().lower()
    if norm_verdict not in EARNESTNESS_LABELS:
        console.print(f"[red]Label must be one of {list(EARNESTNESS_LABELS)}[/red]")
        raise typer.Exit(1)
    try:
        norm_reason = format_reject_reasons(reason, strict=True)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    target = init_db(db)
    with db_session(target) as conn:
        set_earnestness_label(
            conn,
            f"steam:{appid}",
            norm_verdict,
            reject_reason=norm_reason,
            needs_revisit=revisit,
            source="manual",
            notes=notes,
        )
    suffix = f" (reasons={norm_reason})" if norm_reason else ""
    rev_tag = " [flagged to revisit]" if revisit else ""
    console.print(f"[green]Labeled steam:{appid} as '{norm_verdict}'{suffix}{rev_tag}.[/green]")


@app.command()
def anchor(
    appid: int = typer.Argument(..., help="Steam AppID to anchor-label (legacy)."),
    tier: str = typer.Argument(..., help="Legacy effort tier: high, medium, low, or slop."),
    notes: Optional[str] = typer.Option(None, help="Optional notes."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Assign a legacy anchor tier (and map to earnestness_labels)."""
    if tier not in ANCHOR_TIER_SCORES:
        console.print(f"[red]Tier must be one of {list(ANCHOR_TIER_SCORES)}[/red]")
        raise typer.Exit(1)
    target = init_db(db)
    mapped = LEGACY_TIER_TO_EARNESTNESS[tier]
    with db_session(target) as conn:
        set_anchor_label(conn, f"steam:{appid}", tier, notes=notes)
        set_earnestness_label(conn, f"steam:{appid}", mapped, source="legacy_anchor", notes=notes)
    console.print(
        f"[green]Anchored steam:{appid} as '{tier}' (mapped to earnestness='{mapped}').[/green]"
    )


@app.command("import-seeds")
def import_seeds(
    csv_path: Path = typer.Argument(
        ...,
        help="CSV file with columns: appid,label[,reject_reason,notes] (or legacy appid,tier[,score,notes]).",
    ),
    ingest_missing: bool = typer.Option(
        True, "--ingest-missing/--no-ingest", help="Automatically fetch games not yet in the DB."
    ),
    source_name: str = typer.Option("seed_csv", help="Source tag stored in earnestness_labels."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Bulk-import labeled earnestness seed games from a CSV file."""
    if not csv_path.exists():
        console.print(f"[red]Seed file not found: {csv_path}[/red]")
        raise typer.Exit(1)

    entries: list[tuple[int, str, str | None, str | None]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        is_v5 = "label" in fieldnames
        is_legacy = "tier" in fieldnames and not is_v5
        if not (is_v5 or is_legacy):
            console.print(
                "[red]CSV must have columns 'appid,label[,reject_reason,notes]' or legacy 'appid,tier[,score,notes]'.[/red]"
            )
            raise typer.Exit(1)

        for row in reader:
            raw_id = (row.get("appid") or "").strip()
            if not raw_id or raw_id.startswith("#"):
                continue
            if not raw_id.isdigit():
                console.print(f"[yellow]Skipping invalid appid: {raw_id}[/yellow]")
                continue
            notes = (row.get("notes") or "").strip() or None

            if is_v5:
                lbl = (row.get("label") or "").strip().lower()
                if lbl not in EARNESTNESS_LABELS:
                    console.print(f"[yellow]Skipping appid {raw_id}: invalid label '{lbl}'[/yellow]")
                    continue
                raw_reason = (row.get("reject_reason") or "").strip() or None
                try:
                    reason = format_reject_reasons(raw_reason, strict=True)
                except ValueError:
                    console.print(
                        f"[yellow]Skipping appid {raw_id}: invalid reject_reason '{raw_reason}'[/yellow]"
                    )
                    continue
                entries.append((int(raw_id), lbl, reason, notes))
            else:
                tier = (row.get("tier") or "").strip().lower()
                if tier not in LEGACY_TIER_TO_EARNESTNESS:
                    console.print(f"[yellow]Skipping appid {raw_id}: invalid tier '{tier}'[/yellow]")
                    continue
                entries.append((int(raw_id), LEGACY_TIER_TO_EARNESTNESS[tier], None, notes))

    if not entries:
        console.print("[yellow]No valid seed rows found.[/yellow]")
        raise typer.Exit(1)

    target = init_db(db)
    with db_session(target) as conn:
        if ingest_missing:
            appids = [e[0] for e in entries]
            console.print(f"Ensuring {len(appids)} seed games are ingested from Steam...")
            ingest_appids(
                conn,
                appids,
                skip_existing=True,
                fetch_reviews=True,
                on_progress=lambda i, n, aid, msg: console.print(f"[{i}/{n}] {aid}: {msg}"),
            )

        existing = {
            int(r[0]) for r in conn.execute("SELECT appid FROM steam_games").fetchall()
        }
        labeled = 0
        for appid, lbl, reason, notes in entries:
            if appid not in existing:
                console.print(f"[yellow]Skipping label for {appid} (not in DB)[/yellow]")
                continue
            set_earnestness_label(
                conn,
                f"steam:{appid}",
                lbl,
                reject_reason=reason,
                source=source_name,
                notes=notes,
            )
            labeled += 1

    console.print(f"[green]Imported {labeled} earnestness seed labels from {csv_path}.[/green]")


@app.command("export-labels")
def export_labels_cmd(
    out_path: Path = typer.Argument(
        ...,
        help="Destination path (.csv or .jsonl) for plain-text human labels.",
    ),
    manual_only: bool = typer.Option(
        False,
        "--manual-only",
        help="Export only manual/UI labels (excluding seed_csv / legacy_anchor rows).",
    ),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Export earnestness labels to git-friendly CSV or JSONL."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        count = export_labels_to_file(conn, out_path, manual_only=manual_only)
    console.print(f"[green]Exported {count} earnestness labels to {out_path}.[/green]")


@app.command("import-labels")
def import_labels_cmd(
    in_path: Path = typer.Argument(
        ...,
        help="Source label file (.csv or .jsonl) to import into earnestness_labels.",
    ),
    ingest_missing: bool = typer.Option(
        False,
        "--ingest-missing/--no-ingest",
        help="Automatically fetch Steam games not yet in the database.",
    ),
    overwrite: bool = typer.Option(
        True,
        "--overwrite/--no-overwrite",
        help="Overwrite existing earnestness labels for matching AppIDs.",
    ),
    source_name: str = typer.Option("import", help="Default source tag if missing in file."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Import plain-text CSV or JSONL earnestness labels into the database."""
    if not in_path.exists():
        console.print(f"[red]Label file not found: {in_path}[/red]")
        raise typer.Exit(1)

    target = init_db(db)
    with db_session(target) as conn:
        stats = import_labels_from_file(
            conn,
            in_path,
            ingest_missing=ingest_missing,
            overwrite=overwrite,
            default_source=source_name,
            on_progress=lambda i, n, aid, msg: console.print(f"[{i}/{n}] {aid}: {msg}"),
        )
    console.print(
        f"[green]Import complete from {in_path}:[/green] "
        f"imported={stats['imported']}, skipped_existing={stats['skipped_existing']}, "
        f"skipped_missing={stats['skipped_missing']}, invalid={stats['invalid']}"
    )


@app.command("ai-label")
def ai_label_cmd(
    appid: int = typer.Argument(..., help="Steam AppID to review."),
    verdict: str = typer.Argument(..., help="AI earnestness label: earnest, borderline, or reject."),
    reason: Optional[list[str]] = typer.Option(
        None,
        help="Optional reject reason(s) (repeatable or comma-separated).",
    ),
    reviewer: str = typer.Option("ai", help="AI reviewer identifier (e.g. 'gemini', 'claude')."),
    model: Optional[str] = typer.Option(
        None, help="AI model name used for the review (e.g. 'Gemini 4 Neon')."
    ),
    effort: Optional[str] = typer.Option(
        None, help="Reasoning effort setting used (e.g. 'low', 'medium', 'high', 'max')."
    ),
    confidence: Optional[float] = typer.Option(None, help="Optional AI confidence in [0.0, 1.0]."),
    rationale: Optional[str] = typer.Option(None, help="Short independent rationale."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Record an independent AI review (stored separately from human training labels)."""
    norm_verdict = verdict.strip().lower()
    if norm_verdict not in EARNESTNESS_LABELS:
        console.print(f"[red]Label must be one of {list(EARNESTNESS_LABELS)}[/red]")
        raise typer.Exit(1)
    try:
        norm_reason = format_reject_reasons(reason, strict=True)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    target = init_db(db)
    with db_session(target) as conn:
        set_ai_review(
            conn,
            f"steam:{appid}",
            norm_verdict,
            reject_reason=norm_reason,
            reviewer=reviewer,
            model_name=model,
            reasoning_effort=effort,
            confidence=confidence,
            rationale=rationale,
        )
    meta = f" [{model}{f' / {effort}' if effort else ''}]" if model else (f" [effort={effort}]" if effort else "")
    suffix = f" (reasons={norm_reason})" if norm_reason else ""
    console.print(
        f"[green]Recorded AI review ({reviewer}{meta}) for steam:{appid}: '{norm_verdict}'{suffix}.[/green]"
    )


@app.command("export-review-packet")
def export_review_packet_cmd(
    out_path: Path = typer.Argument(
        ..., help="Output path (.json or .jsonl) for strictly blind game dossiers."
    ),
    scope: str = typer.Option(
        "human_labeled",
        help="Which games to include: 'human_labeled', 'unlabeled', or 'all'.",
    ),
    reviewer: str = typer.Option("ai", help="AI reviewer name (used to skip already-reviewed games)."),
    include_reviewed: bool = typer.Option(
        False, "--include-reviewed", help="Include games this AI reviewer already reviewed."
    ),
    limit: Optional[int] = typer.Option(None, help="Optional max number of games to export."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Export blind game dossiers (zero human labels, zero model scores) for independent AI review."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)
    with db_session(target) as conn:
        count = export_blind_review_packet(
            conn,
            out_path,
            scope=scope,
            reviewer=reviewer,
            only_missing_ai=not include_reviewed,
            limit=limit,
        )
    console.print(
        f"[green]Exported {count} blind game dossiers ({scope}) to {out_path} (no human labels or model scores included).[/green]"
    )


@app.command("import-ai-reviews")
def import_ai_reviews_cmd(
    in_path: Path = typer.Argument(
        ..., help="Source file (.jsonl, .json, or .csv) of independent AI reviews."
    ),
    reviewer: str = typer.Option("ai", help="Default reviewer name if omitted in file."),
    model: Optional[str] = typer.Option(None, help="Default AI model name if omitted in file."),
    effort: Optional[str] = typer.Option(
        None, help="Default reasoning effort if omitted in file (e.g. low, medium, high)."
    ),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Import independent AI reviews into ai_reviews (kept separate from human model training)."""
    if not in_path.exists():
        console.print(f"[red]AI review file not found: {in_path}[/red]")
        raise typer.Exit(1)
    target = init_db(db)
    with db_session(target) as conn:
        stats = import_ai_reviews_from_file(
            conn,
            in_path,
            default_reviewer=reviewer,
            default_model_name=model,
            default_reasoning_effort=effort,
        )
    console.print(
        f"[green]Imported AI reviews from {in_path}:[/green] "
        f"imported={stats['imported']}, skipped_missing={stats['skipped_missing']}, invalid={stats['invalid']}"
    )


@app.command("export-ai-reviews")
def export_ai_reviews_cmd(
    out_path: Path = typer.Argument(..., help="Destination path (.csv or .jsonl) for AI reviews."),
    reviewer: Optional[str] = typer.Option(None, help="Optional filter for a single AI reviewer."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Export independent AI reviews to git-friendly CSV or JSONL."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)
    with db_session(target) as conn:
        count = export_ai_reviews_to_file(conn, out_path, reviewer=reviewer)
    console.print(f"[green]Exported {count} AI reviews to {out_path}.[/green]")


@app.command("review-diff")
def review_diff_cmd(
    reviewer: Optional[str] = typer.Option(None, help="AI reviewer name to compare against."),
    show_all: bool = typer.Option(False, "--all", help="Show agreements as well as disagreements."),
    limit: int = typer.Option(30, help="Max rows to print in the comparison table."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Compare human earnestness labels vs. an independent AI reviewer to surface disagreements & biases."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        report = compute_human_ai_diff(conn, reviewer=reviewer)

    if not report["reviewer"]:
        console.print(
            "[yellow]No AI reviews recorded yet. Run `steamsieve export-review-packet` and `steamsieve import-ai-reviews` first.[/yellow]"
        )
        return

    model_tag = ""
    if report.get("model_name") or report.get("reasoning_effort"):
        parts = [p for p in (report.get("model_name"), f"effort={report['reasoning_effort']}" if report.get("reasoning_effort") else None) if p]
        model_tag = f" ({', '.join(parts)})"
    console.print(
        f"[bold]Human vs. AI Review Audit[/bold] — reviewer=[cyan]{report['reviewer']}[/cyan]{model_tag} | "
        f"Overlap={report['overlap_count']} (Human-only={report['human_only_count']}, AI-only={report['ai_only_count']})"
    )
    console.print(
        f"Exact Agreement: [bold]{_fmt_pct(report['exact_agreement_rate'])}[/bold] "
        f"({report['exact_agreement_count']}/{report['overlap_count']}) | "
        f"Cohen's Kappa: [bold]{_fmt_metric(report['cohen_kappa'])}[/bold] | "
        f"Major Flips (E↔R): [red]{report['major_flip_count']}[/red]"
    )
    console.print(
        f"Directional Bias: You stricter={report['human_stricter_count']} | AI stricter={report['ai_stricter_count']}"
    )

    m = report["confusion_matrix"]
    mtable = Table(title=f"Confusion Matrix (Rows = Human, Cols = AI:{report['reviewer']})")
    mtable.add_column("Human \\ AI", style="cyan")
    mtable.add_column("Earnest", justify="right")
    mtable.add_column("Borderline", justify="right")
    mtable.add_column("Reject", justify="right")
    for h_lbl in EARNESTNESS_LABELS:
        mtable.add_row(
            h_lbl,
            str(m[h_lbl]["earnest"]),
            str(m[h_lbl]["borderline"]),
            str(m[h_lbl]["reject"]),
        )
    console.print(mtable)

    items = report["items"] if show_all else [it for it in report["items"] if not it["agree"]]
    items = items[:limit]
    if items:
        dtable = Table(
            title=f"{'All Overlap' if show_all else 'Human vs. AI Disagreements'} ({len(items)} shown)"
        )
        dtable.add_column("AppID", style="dim")
        dtable.add_column("Title")
        dtable.add_column("Human")
        dtable.add_column(f"AI ({report['reviewer']})")
        dtable.add_column("Model", justify="right")
        dtable.add_column("AI Rationale")
        for it in items:
            h_str = it["human_label"] + (
                f" ({','.join(it['human_reasons'])})" if it["human_reasons"] else ""
            )
            a_str = it["ai_label"] + (
                f" ({','.join(it['ai_reasons'])})" if it["ai_reasons"] else ""
            )
            dtable.add_row(
                str(it["appid"]),
                it["title"][:28],
                h_str,
                a_str,
                _fmt_pct(it["p_earnest"]),
                (it["ai_rationale"] or "")[:70],
            )
        console.print(dtable)


@app.command("review-compare")
def review_compare_cmd(
    reviewer_a: str = typer.Argument(..., help="First AI reviewer slug (e.g. 'claude-code')."),
    reviewer_b: str = typer.Argument(..., help="Second AI reviewer slug (e.g. 'claude-opus-high')."),
    limit: int = typer.Option(30, help="Max shifted games to print."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Compare two AI reviewers side-by-side (and against human labels) on their shared games."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        rep = compare_ai_reviewers(conn, reviewer_a, reviewer_b)

    da = rep["diff_a"]
    db_rep = rep["diff_b"]
    summary = Table(title="Human Alignment Comparison")
    summary.add_column("Reviewer", style="cyan")
    summary.add_column("Model / Effort")
    summary.add_column("Overlap", justify="right")
    summary.add_column("Agree %", justify="right", style="bold")
    summary.add_column("Kappa", justify="right", style="bold")
    summary.add_column("Major Flips", justify="right")
    summary.add_column("You Stricter / AI Stricter", justify="right")
    for name, d in ((reviewer_a, da), (reviewer_b, db_rep)):
        meta = " / ".join(
            p for p in (d.get("model_name"), d.get("reasoning_effort")) if p
        )
        summary.add_row(
            name,
            meta or "—",
            str(d["overlap_count"]),
            _fmt_pct(d["exact_agreement_rate"]),
            _fmt_metric(d["cohen_kappa"]),
            str(d["major_flip_count"]),
            f"{d['human_stricter_count']} / {d['ai_stricter_count']}",
        )
    console.print(summary)

    console.print(
        f"[bold]{reviewer_a} vs. {reviewer_b}[/bold] — Shared={rep['shared_count']} | "
        f"Agreement={_fmt_pct(rep['ab_agreement_rate'])} ({rep['ab_agreement_count']}/{rep['shared_count']}) | "
        f"Kappa={_fmt_metric(rep['ab_cohen_kappa'])} | "
        f"Moved closer to Human: {reviewer_b}={rep['b_closer_to_human']}, {reviewer_a}={rep['a_closer_to_human']}"
    )

    shifts = rep["shifts"][:limit]
    if shifts:
        stable = Table(title=f"Verdict Shifts: {reviewer_a} → {reviewer_b} ({len(shifts)} shown)")
        stable.add_column("AppID", style="dim")
        stable.add_column("Title")
        stable.add_column("Human")
        stable.add_column(reviewer_a)
        stable.add_column(reviewer_b)
        stable.add_column("Closer?")
        stable.add_column(f"{reviewer_b} Rationale")
        for s in shifts:
            stable.add_row(
                str(s["appid"]),
                s["title"][:26],
                s["human_label"] or "—",
                s["a_label"],
                s["b_label"],
                s["closer_to_human"] or "—",
                (s["b_rationale"] or "")[:65],
            )
        console.print(stable)


@app.command("label-ui")
def label_ui(
    host: str = typer.Option("127.0.0.1", help="Host interface."),
    port: int = typer.Option(8765, help="Port for local labeling web app."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Start the local labeling and score explorer web UI."""
    target = init_db(db)
    console.print(f"[green]Starting SteamSieve UI at http://{host}:{port}[/green]")
    web_app = create_app(target)
    uvicorn.run(web_app, host=host, port=port, log_level="warning")


def _fmt_metric(val: float | None, decimals: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{decimals}f}"


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100.0:.1f}%"


def _style_verdict(verdict: str | None) -> str:
    if verdict == "PASS":
        return "[green]PASS[/green]"
    if verdict == "FILTER":
        return "[red]FILTER[/red]"
    if verdict == "REVIEW":
        return "[yellow]REVIEW[/yellow]"
    return verdict or ""


@app.command()
def train(
    min_labels: int = typer.Option(8, help="Minimum binary labeled items required."),
    pass_threshold: float = typer.Option(
        DEFAULT_PASS_THRESHOLD, help="Minimum P(earnest) for PASS verdict."
    ),
    filter_threshold: float = typer.Option(
        DEFAULT_FILTER_THRESHOLD, help="Below this P(earnest), games receive FILTER verdict."
    ),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Train calibrated full and cold-start LightGBM earnestness classifiers."""
    target = init_db(db)
    with db_session(target) as conn:
        report = train_earnestness_models(
            conn,
            min_labeled_items=min_labels,
            pass_threshold=pass_threshold,
            filter_threshold=filter_threshold,
        )

    cv_strat = report["full_cv"].get("cv_strategy", "none")
    n_splits = report["full_cv"].get("n_splits", 0)
    console.print(
        f"[green]Trained model {report['version']}[/green] on {report['n_labeled']} binary items "
        f"(earnest={report['n_earnest']}, reject={report['n_reject']}, borderline={report['n_borderline']} held out) "
        f"across {report['n_groups']} publisher groups ({cv_strat}, {n_splits}-fold)."
    )
    console.print(
        f"Full CV ROC-AUC: {_fmt_metric(report['full_cv']['roc_auc'])} | "
        f"Earnest PR-AUC: {_fmt_metric(report['full_cv']['pr_auc'])} | "
        f"Reject PR-AUC: {_fmt_metric(report['full_cv']['reject_pr_auc'])} | "
        f"Brier: {_fmt_metric(report['full_cv']['brier'])}"
    )
    console.print(
        f"Cold-start CV ROC-AUC: {_fmt_metric(report['cold_cv']['roc_auc'])} | "
        f"Earnest PR-AUC: {_fmt_metric(report['cold_cv']['pr_auc'])} | "
        f"Reject PR-AUC: {_fmt_metric(report['cold_cv']['reject_pr_auc'])} | "
        f"Brier: {_fmt_metric(report['cold_cv']['brier'])}"
    )
    console.print(
        f"Blended CV ROC-AUC: {_fmt_metric(report['blended_cv']['roc_auc'])} | "
        f"Reject PR-AUC: {_fmt_metric(report['blended_cv']['reject_pr_auc'])} | "
        f"Brier: {_fmt_metric(report['blended_cv']['brier'])}"
    )
    probes = report.get("active_probes") or []
    console.print(
        f"Calibrators: full={report['full_calibrator']}, cold={report['cold_calibrator']} | "
        f"Active probes: {', '.join(probes) if probes else 'none'}"
    )

    table = Table(title="Top Feature Importances")
    table.add_column("Feature", style="cyan")
    table.add_column("Splits", justify="right")
    for feat, imp in report["top_importances"]:
        table.add_row(feat, str(imp))
    console.print(table)


@app.command()
def evaluate(
    top_errors: int = typer.Option(15, help="Number of worst out-of-fold misses to display."),
    sort_by: str = typer.Option(
        "full", help="Rank errors by: 'full', 'cold', or 'blended'."
    ),
    min_labels: int = typer.Option(8, help="Minimum binary labeled items required."),
    pass_threshold: float = typer.Option(
        DEFAULT_PASS_THRESHOLD, help="PASS threshold for verdict and flagged-recall reporting."
    ),
    filter_threshold: float = typer.Option(
        DEFAULT_FILTER_THRESHOLD, help="FILTER threshold for verdict and caught-recall reporting."
    ),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Run publisher-grouped CV and inspect ROC-AUC, PR-AUC, per-reason recall, and threshold tradeoffs."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        report = evaluate_cv_models(
            conn,
            min_labeled_items=min_labels,
            pass_threshold=pass_threshold,
            filter_threshold=filter_threshold,
        )

    cv_strat = report["full_cv"].get("cv_strategy", "none")
    n_splits = report["full_cv"].get("n_splits", 0)
    console.print(
        f"[bold]Earnestness CV Evaluation[/bold] — {report['n_labeled']} binary items "
        f"(earnest={report['n_earnest']}, reject={report['n_reject']}, borderline={report['n_borderline']} held out), "
        f"{report['n_groups']} publisher groups ({cv_strat}, {n_splits}-fold)"
    )

    summary = Table(title="Overall OOF Classification Performance")
    summary.add_column("Model", style="cyan")
    summary.add_column("ROC-AUC", justify="right", style="bold")
    summary.add_column("Earnest PR-AUC", justify="right")
    summary.add_column("Reject PR-AUC", justify="right", style="bold")
    summary.add_column("Brier", justify="right")
    summary.add_column("LogLoss", justify="right")
    for name, key in (("Full", "full_cv"), ("Cold-start", "cold_cv"), ("Blended", "blended_cv")):
        m = report[key]
        summary.add_row(
            name,
            _fmt_metric(m["roc_auc"]),
            _fmt_metric(m["pr_auc"]),
            _fmt_metric(m["reject_pr_auc"]),
            _fmt_metric(m["brier"]),
            _fmt_metric(m["log_loss"]),
        )
    console.print(summary)

    probe_cv = report.get("probe_cv") or {}
    if probe_cv:
        ptable = Table(title="Standalone Embedding Probe OOF Performance")
        ptable.add_column("Probe", style="cyan")
        ptable.add_column("Scored", justify="right")
        ptable.add_column("ROC-AUC", justify="right", style="bold")
        ptable.add_column("Reject PR-AUC", justify="right")
        ptable.add_column("Brier", justify="right")
        for col, pm in probe_cv.items():
            ptable.add_row(
                col,
                str(pm["n_scored"]),
                _fmt_metric(pm["roc_auc"]),
                _fmt_metric(pm["reject_pr_auc"]),
                _fmt_metric(pm["brier"]),
            )
        console.print(ptable)

    per_reason = report.get("per_reason") or []
    if per_reason:
        rtable = Table(
            title=(
                f"Per-Reason Reject Recall "
                f"(Caught: P < {filter_threshold:.2f}, Flagged: P < {pass_threshold:.2f})"
            )
        )
        rtable.add_column("Reject Reason", style="cyan")
        rtable.add_column("N", justify="right")
        rtable.add_column("Full Mean P", justify="right")
        rtable.add_column("Full Caught", justify="right", style="bold")
        rtable.add_column("Full Flagged", justify="right")
        rtable.add_column("Cold Mean P", justify="right")
        rtable.add_column("Cold Caught", justify="right")
        rtable.add_column("Cold Flagged", justify="right")
        for row in per_reason:
            rtable.add_row(
                row["reason"],
                str(row["count"]),
                _fmt_pct(row["full_mean_p"]),
                _fmt_pct(row["full_caught_rate"]),
                _fmt_pct(row["full_flagged_rate"]),
                _fmt_pct(row["cold_mean_p"]),
                _fmt_pct(row["cold_caught_rate"]),
                _fmt_pct(row["cold_flagged_rate"]),
            )
        console.print(rtable)

    tradeoffs = report.get("threshold_tradeoffs") or []
    if tradeoffs:
        ttable = Table(title="Threshold Tradeoffs (Hide if P(earnest) < T)")
        ttable.add_column("Threshold T", justify="right", style="cyan")
        ttable.add_column("Full Junk Caught", justify="right", style="bold")
        ttable.add_column("Full Earnest Hidden", justify="right")
        ttable.add_column("Cold Junk Caught", justify="right")
        ttable.add_column("Cold Earnest Hidden", justify="right")
        for row in tradeoffs:
            ttable.add_row(
                f"{row['threshold']:.2f}",
                _fmt_pct(row["full_junk_caught_rate"]),
                _fmt_pct(row["full_earnest_hidden_rate"]),
                _fmt_pct(row["cold_junk_caught_rate"]),
                _fmt_pct(row["cold_earnest_hidden_rate"]),
            )
        console.print(ttable)

    b_sum = report.get("borderline_summary")
    if b_sum:
        btable = Table(title="Held-Out Borderline Games (Not in Binary Fit)")
        btable.add_column("Count", justify="right")
        btable.add_column("Full Mean P", justify="right")
        btable.add_column("Cold Mean P", justify="right")
        btable.add_column("PASS", justify="right", style="green")
        btable.add_column("REVIEW", justify="right", style="yellow")
        btable.add_column("FILTER", justify="right", style="red")
        btable.add_row(
            str(b_sum["count"]),
            _fmt_pct(b_sum["full_mean_p"]),
            _fmt_pct(b_sum["cold_mean_p"]),
            str(b_sum["pass_count"]),
            str(b_sum["review_count"]),
            str(b_sum["filter_count"]),
        )
        console.print(btable)

    err_key = {
        "full": "full_error",
        "cold": "cold_error",
        "blended": "blended_error",
    }.get(sort_by, "full_error")
    records = sorted(
        report.get("oof_records") or [],
        key=lambda r: abs(r[err_key]),
        reverse=True,
    )[:top_errors]

    if records:
        etable = Table(title=f"Top {len(records)} Worst OOF Misses (sorted by {sort_by})")
        etable.add_column("AppID", style="dim")
        etable.add_column("Title")
        etable.add_column("Publisher")
        etable.add_column("Label")
        etable.add_column("P(Full)", justify="right")
        etable.add_column("P(Cold)", justify="right")
        etable.add_column("Verdict", justify="center")
        for r in records:
            lbl = r["label"]
            if r.get("reject_reason"):
                lbl = f"{lbl}:{r['reject_reason']}"
            etable.add_row(
                str(r["appid"] or ""),
                r["title"][:32],
                (r["publisher"] or "")[:18],
                lbl,
                _fmt_pct(r["full_oof"]),
                _fmt_pct(r["cold_oof"]),
                _style_verdict(r["verdict"]),
            )
        console.print(etable)


@app.command()
def score(db: Optional[Path] = typer.Option(None, help="Path to SQLite database.")) -> None:
    """Score all games in the database with P(earnest), sieve verdicts, and SHAP explanations."""
    target = init_db(db)
    with db_session(target) as conn:
        n = score_all_items(conn)
    console.print(f"[green]Scored {n} games with calibrated P(earnest) and SHAP explanations.[/green]")


@app.command()
def inspect(
    appid: Optional[int] = typer.Option(None, help="Inspect one specific Steam AppID."),
    sort: str = typer.Option("lowest", help="Sort order: lowest, highest, or recent."),
    verdict: Optional[str] = typer.Option(None, help="Filter by verdict: PASS, REVIEW, or FILTER."),
    limit: int = typer.Option(20, help="Max rows to show."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Inspect P(earnest) scores, sieve verdicts, and top SHAP reasons in the terminal."""
    target = db or DB_PATH
    with db_session(target) as conn:
        if appid is not None:
            row = conn.execute(
                """
                SELECT i.item_id, i.title, i.publisher_name, i.release_date, g.ai_disclosed,
                       p.effort_score, p.cold_start_score,
                       p.p_earnest, p.p_earnest_full, p.p_earnest_cold, p.verdict,
                       p.confidence, p.reasons_json
                FROM items i
                JOIN steam_games g ON g.item_id = i.item_id
                LEFT JOIN predictions p ON p.item_id = i.item_id
                WHERE g.appid = ?
                """,
                (appid,),
            ).fetchone()
            if not row:
                console.print(f"[red]AppID {appid} not found in database.[/red]")
                raise typer.Exit(1)
            console.print(f"[bold]{row['title']}[/bold] (steam:{appid})")
            console.print(
                f"Publisher: {row['publisher_name']} | Released: {row['release_date']} | "
                f"AI Disclosed: {bool(row['ai_disclosed'])}"
            )
            p_val = row["p_earnest"] if row["p_earnest"] is not None else (
                row["effort_score"] / 100.0 if row["effort_score"] is not None else None
            )
            if p_val is not None:
                p_cold = row["p_earnest_cold"] if row["p_earnest_cold"] is not None else (
                    row["cold_start_score"] / 100.0 if row["cold_start_score"] is not None else None
                )
                console.print(
                    f"P(earnest): [bold]{p_val * 100.0:.1f}%[/bold] | "
                    f"Verdict: {_style_verdict(row['verdict'])} "
                    f"(Cold-start: {_fmt_pct(p_cold)}, Confidence: {row['confidence']:.0%})"
                )
                for reason in json.loads(row["reasons_json"] or "[]"):
                    console.print(f"  - {reason}")
            else:
                console.print("[yellow]Not scored yet. Run `steamsieve train` and `steamsieve score`.[/yellow]")
            return

        order = {
            "lowest": "COALESCE(p.p_earnest, p.effort_score / 100.0) ASC",
            "highest": "COALESCE(p.p_earnest, p.effort_score / 100.0) DESC",
            "recent": "i.release_ts DESC",
        }.get(sort, "COALESCE(p.p_earnest, p.effort_score / 100.0) ASC")

        where_clauses = ["p.effort_score IS NOT NULL"]
        params: list[object] = []
        if verdict is not None:
            norm_v = verdict.strip().upper()
            if norm_v not in VERDICTS:
                console.print(f"[red]Verdict must be one of {list(VERDICTS)}[/red]")
                raise typer.Exit(1)
            where_clauses.append("p.verdict = ?")
            params.append(norm_v)
        params.append(limit)

        rows = conn.execute(
            f"""
            SELECT g.appid, i.title, i.publisher_name, g.ai_disclosed,
                   p.effort_score, p.p_earnest, p.p_earnest_cold, p.verdict,
                   p.confidence, p.reasons_json
            FROM items i
            JOIN steam_games g ON g.item_id = i.item_id
            LEFT JOIN predictions p ON p.item_id = i.item_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY {order}
            LIMIT ?
            """,
            params,
        ).fetchall()

    table = Table(title=f"SteamSieve Earnestness Scores ({sort})")
    table.add_column("AppID", style="dim")
    table.add_column("P(Earnest)", justify="right", style="bold")
    table.add_column("Cold", justify="right")
    table.add_column("Verdict", justify="center")
    table.add_column("Conf", justify="right")
    table.add_column("Title")
    table.add_column("AI", justify="center")
    table.add_column("Top Reason")

    for r in rows:
        reasons = json.loads(r["reasons_json"] or "[]")
        top_reason = reasons[0] if reasons else ""
        p_val = r["p_earnest"] if r["p_earnest"] is not None else r["effort_score"] / 100.0
        p_cold = r["p_earnest_cold"]
        table.add_row(
            str(r["appid"]),
            f"{p_val * 100.0:.1f}%",
            _fmt_pct(p_cold),
            _style_verdict(r["verdict"]),
            f"{r['confidence']:.0%}",
            r["title"][:36],
            "yes" if r["ai_disclosed"] else "",
            top_reason,
        )
    console.print(table)


if __name__ == "__main__":
    app()
