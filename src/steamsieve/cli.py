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
    db_session,
    get_db_stats,
    init_db,
    set_anchor_label,
)
from steamsieve.features.extractor import extract_all_features
from steamsieve.labeling.web import create_app
from steamsieve.model.score import score_all_items
from steamsieve.model.train import DEFAULT_MODEL_PATH, train_effort_models
from steamsieve.sources.steam import SteamSource, ingest_appids, ingest_curator

app = typer.Typer(help="SteamSieve: estimate genuine craft & effort on Steam listings.")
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
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Extract text/image embeddings, cross-catalog similarity, and tabular features."""
    target = init_db(db)
    with db_session(target) as conn:
        n = extract_all_features(
            conn,
            backend=backend,
            download_images=not no_images,
            on_progress=lambda i, total, iid: (
                console.print(f"Processed visuals [{i}/{total}] {iid}")
                if (i == total or i % 10 == 0)
                else None
            ),
        )
    console.print(f"[green]Extracted features for {n} games.[/green]")


@app.command()
def anchor(
    appid: int = typer.Argument(..., help="Steam AppID to anchor-label."),
    tier: str = typer.Argument(..., help="Effort tier: high, medium, low, or slop."),
    notes: Optional[str] = typer.Option(None, help="Optional notes."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Assign a direct anchor effort tier to a Steam game."""
    if tier not in ANCHOR_TIER_SCORES:
        console.print(f"[red]Tier must be one of {list(ANCHOR_TIER_SCORES)}[/red]")
        raise typer.Exit(1)
    target = init_db(db)
    with db_session(target) as conn:
        set_anchor_label(conn, f"steam:{appid}", tier, notes=notes)
    console.print(f"[green]Anchored steam:{appid} as '{tier}' ({ANCHOR_TIER_SCORES[tier]}).[/green]")


@app.command("import-seeds")
def import_seeds(
    csv_path: Path = typer.Argument(..., help="CSV file with columns: appid,tier[,score,notes]"),
    ingest_missing: bool = typer.Option(
        True, "--ingest-missing/--no-ingest", help="Automatically fetch games not yet in the DB."
    ),
    source_name: str = typer.Option("seed_csv", help="Source tag stored in anchor_labels."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Bulk-import known high-effort and low-effort seed games from a CSV file."""
    if not csv_path.exists():
        console.print(f"[red]Seed file not found: {csv_path}[/red]")
        raise typer.Exit(1)

    entries: list[tuple[int, str, float | None, str | None]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_id = (row.get("appid") or "").strip()
            tier = (row.get("tier") or "").strip().lower()
            if not raw_id or raw_id.startswith("#"):
                continue
            if not raw_id.isdigit():
                console.print(f"[yellow]Skipping invalid appid: {raw_id}[/yellow]")
                continue
            if tier not in ANCHOR_TIER_SCORES:
                console.print(f"[yellow]Skipping appid {raw_id}: invalid tier '{tier}'[/yellow]")
                continue
            raw_score = (row.get("score") or "").strip()
            score = float(raw_score) if raw_score else None
            notes = (row.get("notes") or "").strip() or None
            entries.append((int(raw_id), tier, score, notes))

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
        anchored = 0
        for appid, tier, score, notes in entries:
            if appid not in existing:
                console.print(f"[yellow]Skipping anchor for {appid} (not in DB)[/yellow]")
                continue
            set_anchor_label(
                conn,
                f"steam:{appid}",
                tier,
                numeric_score=score,
                source=source_name,
                notes=notes,
            )
            anchored += 1

    console.print(f"[green]Anchored {anchored} seed games from {csv_path}.[/green]")


@app.command("label-ui")
def label_ui(
    host: str = typer.Option("127.0.0.1", help="Host interface."),
    port: int = typer.Option(8765, help="Port for local labeling web app."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Start the local side-by-side pairwise labeling and score explorer web UI."""
    target = init_db(db)
    console.print(f"[green]Starting SteamSieve UI at http://{host}:{port}[/green]")
    web_app = create_app(target)
    uvicorn.run(web_app, host=host, port=port, log_level="warning")


@app.command()
def train(
    min_labels: int = typer.Option(6, help="Minimum labeled items required."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Train full and cold-start LightGBM effort models from pairwise + anchor labels."""
    target = init_db(db)
    with db_session(target) as conn:
        report = train_effort_models(conn, min_labeled_items=min_labels)

    console.print(f"[green]Trained model {report['version']}[/green] on {report['n_labeled']} labeled items.")
    console.print(
        f"Full CV MAE: {report['full_cv']['cv_mae']} | Spearman: {report['full_cv']['cv_spearman']}"
    )
    console.print(
        f"Cold-start CV MAE: {report['cold_cv']['cv_mae']} | Spearman: {report['cold_cv']['cv_spearman']}"
    )

    table = Table(title="Top Feature Importances")
    table.add_column("Feature", style="cyan")
    table.add_column("Splits", justify="right")
    for feat, imp in report["top_importances"]:
        table.add_row(feat, str(imp))
    console.print(table)


@app.command()
def score(db: Optional[Path] = typer.Option(None, help="Path to SQLite database.")) -> None:
    """Score all games in the database and compute SHAP explanations."""
    target = init_db(db)
    with db_session(target) as conn:
        n = score_all_items(conn)
    console.print(f"[green]Scored {n} games with SHAP explanations.[/green]")


@app.command()
def inspect(
    appid: Optional[int] = typer.Option(None, help="Inspect one specific Steam AppID."),
    sort: str = typer.Option("lowest", help="Sort order: lowest, highest, or recent."),
    limit: int = typer.Option(20, help="Max rows to show."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Inspect effort scores and top SHAP reasons in the terminal."""
    target = db or DB_PATH
    with db_session(target) as conn:
        if appid is not None:
            row = conn.execute(
                """
                SELECT i.item_id, i.title, i.publisher_name, i.release_date, g.ai_disclosed,
                       p.effort_score, p.cold_start_score, p.confidence, p.reasons_json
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
            console.print(f"Publisher: {row['publisher_name']} | Released: {row['release_date']} | AI Disclosed: {bool(row['ai_disclosed'])}")
            if row["effort_score"] is not None:
                console.print(
                    f"Effort Score: [bold]{row['effort_score']:.1f}/100[/bold] "
                    f"(Cold-start: {row['cold_start_score']:.1f}, Confidence: {row['confidence']:.0%})"
                )
                for reason in json.loads(row["reasons_json"] or "[]"):
                    console.print(f"  - {reason}")
            else:
                console.print("[yellow]Not scored yet. Run `steamsieve train` and `steamsieve score`.[/yellow]")
            return

        order = {
            "lowest": "p.effort_score ASC",
            "highest": "p.effort_score DESC",
            "recent": "i.release_ts DESC",
        }.get(sort, "p.effort_score ASC")

        rows = conn.execute(
            f"""
            SELECT g.appid, i.title, i.publisher_name, g.ai_disclosed,
                   p.effort_score, p.confidence, p.reasons_json
            FROM items i
            JOIN steam_games g ON g.item_id = i.item_id
            LEFT JOIN predictions p ON p.item_id = i.item_id
            WHERE p.effort_score IS NOT NULL
            ORDER BY {order}
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    table = Table(title=f"SteamSieve Scores ({sort})")
    table.add_column("AppID", style="dim")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Conf", justify="right")
    table.add_column("Title")
    table.add_column("AI", justify="center")
    table.add_column("Top Reason")

    for r in rows:
        reasons = json.loads(r["reasons_json"] or "[]")
        top_reason = reasons[0] if reasons else ""
        table.add_row(
            str(r["appid"]),
            f"{r['effort_score']:.1f}",
            f"{r['confidence']:.0%}",
            r["title"][:40],
            "yes" if r["ai_disclosed"] else "",
            top_reason,
        )
    console.print(table)


if __name__ == "__main__":
    app()
