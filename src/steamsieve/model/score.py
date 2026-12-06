"""Score all Steam games with calibrated P(earnest), sieve verdicts, and SHAP explanations."""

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
from steamsieve.model.train import (
    DEFAULT_FILTER_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEFAULT_PASS_THRESHOLD,
    apply_calibrator,
    load_feature_dataframe,
    probability_to_verdict,
)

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
    "pub_steam_total_games": ("Publisher live Steam catalog size", "{:.0f}"),
    "pub_steam_max_90d_burst": ("Publisher peak 90d Steam release burst", "{:.0f}"),
    "pub_steam_games_per_year": ("Publisher live Steam release pace", "{:.1f}/yr"),
    "pub_steam_median_gap_days": ("Publisher median days between releases", "{:.0f}d"),
    "pub_steam_title_template_ratio": ("Publisher title-template repetition", "{:.0%}"),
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
    "emb_text_earnest_probe": ("Store text earnestness signal", "{:.0%}"),
    "emb_capsule_earnest_probe": ("Capsule art earnestness signal", "{:.0%}"),
    "emb_screenshot_earnest_probe": ("Screenshot earnestness signal", "{:.0%}"),
}


def _extract_positive_shap_matrix(raw_shap: Any) -> np.ndarray:
    """Normalize TreeExplainer output for binary LightGBM to shape (n_samples, n_features)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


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
    return f"{sign}{shap_val:.2f}: {label} ({val_str})"


def score_all_items(
    conn: sqlite3.Connection,
    model_path: Path | None = None,
    top_k_reasons: int = 5,
) -> int:
    """Predict calibrated P(earnest), cold-start P(earnest), verdict, and SHAP reasons."""
    src_path = model_path or DEFAULT_MODEL_PATH
    if not src_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {src_path}. Run `steamsieve train` first."
        )

    artifact = joblib.load(src_path)
    full_model = artifact["full_model"]
    cold_model = artifact["cold_start_model"]
    full_calibrator = artifact.get("full_calibrator")
    cold_calibrator = artifact.get("cold_calibrator")
    full_features: list[str] = artifact["full_features"]
    cold_features: list[str] = artifact["cold_start_features"]
    embedding_probes: dict[str, Any] = artifact.get("embedding_probes") or {}
    pass_threshold = float(artifact.get("pass_threshold", DEFAULT_PASS_THRESHOLD))
    filter_threshold = float(artifact.get("filter_threshold", DEFAULT_FILTER_THRESHOLD))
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

    raw_full = full_model.predict_proba(X_full)[:, 1]
    raw_cold = cold_model.predict_proba(X_cold)[:, 1]
    full_probs = apply_calibrator(full_calibrator, raw_full)
    cold_probs = apply_calibrator(cold_calibrator, raw_cold)

    # SHAP explanations on both binary models (log-odds space for class 1 = earnest)
    full_explainer = shap.TreeExplainer(full_model)
    cold_explainer = shap.TreeExplainer(cold_model)
    full_shap = _extract_positive_shap_matrix(full_explainer.shap_values(X_full))
    cold_shap = _extract_positive_shap_matrix(cold_explainer.shap_values(X_cold))

    review_counts = {
        r["item_id"]: int(r["total_reviews"] or 0)
        for r in conn.execute("SELECT item_id, total_reviews FROM steam_reviews_summary").fetchall()
    }

    now = utc_now_iso()
    for i, item_id in enumerate(df.index):
        approx_reviews = float(review_counts.get(item_id, 0))

        # Smoothly blend cold-start model -> full model as reviews arrive (0 -> 20 reviews)
        alpha = min(max(approx_reviews / 20.0, 0.0), 1.0)
        p_full = float(full_probs[i])
        p_cold = float(cold_probs[i])
        p_earnest = float(alpha * p_full + (1.0 - alpha) * p_cold)
        verdict = probability_to_verdict(p_earnest, pass_threshold, filter_threshold)

        # Confidence combines feature completeness, review coverage, full/cold agreement, and margin
        non_null_frac = float(X_full.iloc[i].notna().mean())
        disagreement = abs(p_full - p_cold)
        margin = abs(p_earnest - 0.5) * 2.0
        confidence = float(
            np.clip(
                0.35 * non_null_frac + 0.25 * alpha + 0.20 * (1.0 - disagreement) + 0.20 * margin,
                0.10,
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
            if abs(float(shap_row[j])) >= 0.03
        ]

        conn.execute(
            """
            INSERT INTO predictions (
                item_id, effort_score, cold_start_score,
                p_earnest, p_earnest_full, p_earnest_cold, verdict,
                confidence, model_version, reasons_json, scored_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                effort_score = excluded.effort_score,
                cold_start_score = excluded.cold_start_score,
                p_earnest = excluded.p_earnest,
                p_earnest_full = excluded.p_earnest_full,
                p_earnest_cold = excluded.p_earnest_cold,
                verdict = excluded.verdict,
                confidence = excluded.confidence,
                model_version = excluded.model_version,
                reasons_json = excluded.reasons_json,
                scored_at = excluded.scored_at
            """,
            (
                item_id,
                p_earnest * 100.0,
                p_cold * 100.0,
                p_earnest,
                p_full,
                p_cold,
                verdict,
                confidence,
                version,
                json.dumps(reasons),
                now,
            ),
        )

    conn.commit()
    return len(df)
