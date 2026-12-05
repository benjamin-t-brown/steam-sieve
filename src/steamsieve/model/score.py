"""Score all Steam games using trained LightGBM models and generate SHAP explanations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from steamsieve.db import utc_now_iso
from steamsieve.model.probes import (
    EMBEDDING_PROBE_FEATURES,
    load_embedding_table,
    predict_embedding_probes,
)
from steamsieve.model.train import DEFAULT_MODEL_PATH, load_feature_dataframe

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "pos_median_playtime_hrs": ("Median positive review playtime", "{:.1f} hrs"),
    "neg_median_playtime_hrs": ("Median negative review playtime", "{:.1f} hrs"),
    "pos_p90_playtime_hrs": ("90th-pct positive playtime", "{:.1f} hrs"),
    "positive_ratio": ("Positive review ratio", "{:.0%}"),
    "log_total_reviews": ("Review volume (log)", "{:.1f}"),
    "low_game_count_pos_ratio": ("Positive reviews from tiny accounts", "{:.0%}"),
    "free_key_pos_ratio": ("Free/key positive review share", "{:.0%}"),
    "review_burstiness_48h": ("48h review burst concentration", "{:.0%}"),
    "slop_keyword_neg_ratio": ("Slop/asset-flip mentions in neg reviews", "{:.0%}"),
    "median_review_len": ("Median review length", "{:.0f} chars"),
    "ai_disclosed": ("AI-generated content disclosed", "{:.0f}"),
    "ai_is_art_assets": ("AI used for visual/audio assets", "{:.0f}"),
    "pub_games_last_365d": ("Publisher releases in past 365d", "{:.0f}"),
    "pub_games_per_year": ("Publisher release cadence", "{:.1f}/yr"),
    "pub_ai_disclosed_ratio": ("Publisher AI-disclosure rate", "{:.0%}"),
    "pub_other_avg_pos_ratio": ("Publisher other-game positive rate", "{:.0%}"),
    "pub_other_avg_playtime_hrs": ("Publisher other-game playtime", "{:.1f} hrs"),
    "capsule_screenshot_cosine": ("Capsule-to-screenshot visual match", "{:.2f}"),
    "screenshot_diversity": ("In-game screenshot diversity", "{:.2f}"),
    "screenshot_visual_entropy": ("Screenshot visual complexity", "{:.2f}"),
    "max_other_pub_text_sim_recent": ("Description similarity to recent games", "{:.2f}"),
    "max_other_pub_img_sim_recent": ("Screenshot similarity to recent games", "{:.2f}"),
    "max_same_pub_img_sim": ("Visual similarity to same publisher's games", "{:.2f}"),
    "trusted_curator_score": ("Trusted curator endorsement score", "{:.1f}"),
    "metacritic_score": ("Metacritic score", "{:.0f}"),
    "has_demo": ("Playable demo available", "{:.0f}"),
    "achievement_count": ("Steam achievements", "{:.0f}"),
    "language_count": ("Supported languages", "{:.0f}"),
    "price_usd": ("Price", "${:.2f}"),
    "age_days": ("Catalog age", "{:.0f} days"),
    "about_len": ("Store description depth", "{:.0f} chars"),
    "desc_boilerplate_hits": ("Generic marketing boilerplate phrases", "{:.0f}"),
    "title_seo_hits": ("SEO keyword hits in title", "{:.0f}"),
    "screenshot_count": ("Screenshot count", "{:.0f}"),
    "movie_count": ("Trailer count", "{:.0f}"),
    "has_controller_support": ("Controller support", "{:.0f}"),
    "has_cloud_saves": ("Steam Cloud saves", "{:.0f}"),
    "emb_text_effort_probe": ("Store text semantic effort signal", "{:.0f}/100"),
    "emb_capsule_effort_probe": ("Capsule art visual effort signal", "{:.0f}/100"),
    "emb_screenshot_effort_probe": ("Screenshot visual effort signal", "{:.0f}/100"),
}


def _format_reason(feat: str, shap_val: float, raw_val: float) -> str:
    sign = "+" if shap_val >= 0 else ""
    label, fmt = FEATURE_LABELS.get(feat, (feat.replace("_", " "), "{:.2f}"))
    if np.isnan(raw_val):
        val_str = "missing"
    elif fmt == "{:.0f}" and feat.startswith(("has_", "ai_", "is_")):
        val_str = "yes" if raw_val >= 0.5 else "no"
    else:
        try:
            val_str = fmt.format(raw_val)
        except Exception:
            val_str = f"{raw_val:.2f}"
    return f"{sign}{shap_val:.1f} pts: {label} ({val_str})"


def score_all_items(
    conn: sqlite3.Connection,
    model_path: Path | None = None,
    top_k_reasons: int = 5,
) -> int:
    """Predict effort scores, cold-start scores, confidence, and SHAP reasons for all items."""
    src_path = model_path or DEFAULT_MODEL_PATH
    if not src_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {src_path}. Run `steamsieve train` first."
        )

    artifact = joblib.load(src_path)
    full_model = artifact["full_model"]
    cold_model = artifact["cold_start_model"]
    full_features: list[str] = artifact["full_features"]
    cold_features: list[str] = artifact["cold_start_features"]
    embedding_probes: dict[str, Any] = artifact.get("embedding_probes") or {}
    version: str = artifact["version"]

    df = load_feature_dataframe(conn)
    if df.empty:
        return 0

    needed_cols = set(full_features) | set(cold_features)
    if needed_cols.intersection(EMBEDDING_PROBE_FEATURES):
        emb_by_kind = load_embedding_table(conn, list(df.index))
        probe_df = predict_embedding_probes(embedding_probes, emb_by_kind, list(df.index))
        df = pd.concat([df, probe_df], axis=1)

    for col in needed_cols:
        if col not in df.columns:
            df[col] = np.nan

    X_full = df[full_features]
    X_cold = df[cold_features]

    full_preds = np.clip(full_model.predict(X_full), 0.0, 100.0)
    cold_preds = np.clip(cold_model.predict(X_cold), 0.0, 100.0)

    # SHAP explanations on both models
    full_explainer = shap.TreeExplainer(full_model)
    cold_explainer = shap.TreeExplainer(cold_model)
    full_shap = np.asarray(full_explainer.shap_values(X_full))
    cold_shap = np.asarray(cold_explainer.shap_values(X_cold))

    review_counts = {
        r["item_id"]: int(r["total_reviews"] or 0)
        for r in conn.execute("SELECT item_id, total_reviews FROM steam_reviews_summary").fetchall()
    }

    now = utc_now_iso()
    for i, item_id in enumerate(df.index):
        approx_reviews = float(review_counts.get(item_id, 0))

        # Smoothly blend cold-start model -> full model as reviews arrive (0 -> 20 reviews)
        alpha = min(max(approx_reviews / 20.0, 0.0), 1.0)
        blended_score = float(alpha * full_preds[i] + (1.0 - alpha) * cold_preds[i])

        # Confidence combines feature completeness, review availability, and full/cold agreement
        non_null_frac = float(X_full.iloc[i].notna().mean())
        disagreement = abs(float(full_preds[i]) - float(cold_preds[i])) / 100.0
        confidence = float(
            np.clip(
                0.45 * non_null_frac + 0.35 * alpha + 0.20 * (1.0 - disagreement),
                0.1,
                0.99,
            )
        )

        # Pick explanations from whichever model dominates for this item
        if alpha >= 0.4:
            shap_row = full_shap[i]
            feat_names = full_features
            raw_row = X_full.iloc[i]
        else:
            shap_row = cold_shap[i]
            feat_names = cold_features
            raw_row = X_cold.iloc[i]

        top_idx = np.argsort(np.abs(shap_row))[::-1][:top_k_reasons]
        reasons = [
            _format_reason(feat_names[j], float(shap_row[j]), float(raw_row.iloc[j]))
            for j in top_idx
            if abs(float(shap_row[j])) >= 0.1
        ]

        conn.execute(
            """
            INSERT INTO predictions (
                item_id, effort_score, cold_start_score, confidence,
                model_version, reasons_json, scored_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                effort_score = excluded.effort_score,
                cold_start_score = excluded.cold_start_score,
                confidence = excluded.confidence,
                model_version = excluded.model_version,
                reasons_json = excluded.reasons_json,
                scored_at = excluded.scored_at
            """,
            (
                item_id,
                blended_score,
                float(cold_preds[i]),
                confidence,
                version,
                json.dumps(reasons),
                now,
            ),
        )

    conn.commit()
    return len(df)
