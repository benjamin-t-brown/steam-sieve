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
from steamsieve.model.train import DEFAULT_MODEL_PATH, evaluate_cv_models, train_effort_models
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


def _fmt_metric(val: float | None, decimals: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{decimals}f}"


@app.command()
def train(
    min_labels: int = typer.Option(6, help="Minimum labeled items required."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Train full and cold-start LightGBM effort models from pairwise + anchor labels."""
    target = init_db(db)
    with db_session(target) as conn:
        report = train_effort_models(conn, min_labeled_items=min_labels)

    cv_strat = report["full_cv"].get("cv_strategy", "none")
    n_splits = report["full_cv"].get("n_splits", 0)
    console.print(
        f"[green]Trained model {report['version']}[/green] on {report['n_labeled']} labeled items "
        f"across {report['n_groups']} publisher groups ({cv_strat}, {n_splits}-fold)."
    )
    console.print(
        f"Full CV MAE: {_fmt_metric(report['full_cv']['cv_mae'], 2)} | "
        f"RMSE: {_fmt_metric(report['full_cv']['cv_rmse'], 2)} | "
        f"Spearman: {_fmt_metric(report['full_cv']['cv_spearman'], 3)}"
    )
    console.print(
        f"Cold-start CV MAE: {_fmt_metric(report['cold_cv']['cv_mae'], 2)} | "
        f"RMSE: {_fmt_metric(report['cold_cv']['cv_rmse'], 2)} | "
        f"Spearman: {_fmt_metric(report['cold_cv']['cv_spearman'], 3)}"
    )
    console.print(
        f"Blended CV MAE: {_fmt_metric(report['blended_cv']['cv_mae'], 2)} | "
        f"Spearman: {_fmt_metric(report['blended_cv']['cv_spearman'], 3)}"
    )
    probes = report.get("active_probes") or []
    console.print(f"Active embedding probes: {', '.join(probes) if probes else 'none'}")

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
    min_labels: int = typer.Option(6, help="Minimum labeled items required."),
    db: Optional[Path] = typer.Option(None, help="Path to SQLite database."),
) -> None:
    """Run publisher-grouped CV and inspect per-tier calibration and worst misses."""
    target = db or DB_PATH
    if not target.exists():
        console.print(f"[yellow]Database not found at {target}. Run `steamsieve init` first.[/yellow]")
        raise typer.Exit(1)

    with db_session(target) as conn:
        report = evaluate_cv_models(conn, min_labeled_items=min_labels)

    cv_strat = report["full_cv"].get("cv_strategy", "none")
    n_splits = report["full_cv"].get("n_splits", 0)
    console.print(
        f"[bold]Cross-Validation Evaluation[/bold] — {report['n_labeled']} labeled items, "
        f"{report['n_groups']} publisher groups ({cv_strat}, {n_splits}-fold)"
    )

    summary = Table(title="Overall OOF Performance")
    summary.add_column("Model", style="cyan")
    summary.add_column("MAE", justify="right", style="bold")
    summary.add_column("RMSE", justify="right")
    summary.add_column("Spearman", justify="right")
    for label, key in (("Full", "full_cv"), ("Cold-start", "cold_cv"), ("Blended", "blended_cv")):
        m = report[key]
        summary.add_row(
            label,
            _fmt_metric(m["cv_mae"], 2),
            _fmt_metric(m["cv_rmse"], 2),
            _fmt_metric(m["cv_spearman"], 3),
        )
    console.print(summary)

    probe_cv = report.get("probe_cv") or {}
    if probe_cv:
        ptable = Table(title="Standalone Embedding Probe OOF Performance")
        ptable.add_column("Probe", style="cyan")
        ptable.add_column("Scored", justify="right")
        ptable.add_column("MAE", justify="right")
        ptable.add_column("Spearman", justify="right")
        for col, pm in probe_cv.items():
            ptable.add_row(
                col,
                str(pm["n_scored"]),
                _fmt_metric(pm["cv_mae"], 2),
                _fmt_metric(pm["cv_spearman"], 3),
            )
        console.print(ptable)

    per_tier = report.get("per_tier") or []
    if per_tier:
        ttable = Table(title="Per-Tier OOF Calibration & MAE")
        ttable.add_column("Tier", style="cyan")
        ttable.add_column("N", justify="right")
        ttable.add_column("Mean Target", justify="right")
        ttable.add_column("Full Pred", justify="right")
        ttable.add_column("Full MAE", justify="right", style="bold")
        ttable.add_column("Cold Pred", justify="right")
        ttable.add_column("Cold MAE", justify="right")
        for row in per_tier:
            ttable.add_row(
                row["tier"],
                str(row["count"]),
                f"{row['mean_target']:.1f}",
                f"{row['full_mean_pred']:.1f}",
                f"{row['full_mae']:.2f}",
                f"{row['cold_mean_pred']:.1f}",
                f"{row['cold_mae']:.2f}",
            )
        console.print(ttable)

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
        etable.add_column("Tier")
        etable.add_column("Target", justify="right")
        etable.add_column("Full", justify="right")
        etable.add_column("Cold", justify="right")
        etable.add_column("Err", justify="right", style="bold")
        for r in records:
            err = r[err_key]
            sign = "+" if err >= 0 else ""
            etable.add_row(
                str(r["appid"] or ""),
                r["title"][:34],
                (r["publisher"] or "")[:20],
                r["tier"],
                f"{r['target']:.1f}",
                f"{r['full_oof']:.1f}",
                f"{r['cold_oof']:.1f}",
                f"{sign}{err:.1f}",
            )
        console.print(etable)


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
