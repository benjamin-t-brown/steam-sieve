"""Train and evaluate full + cold-start LightGBM effort estimators with publisher-grouped CV."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from steamsieve.config import MODELS_DIR
from steamsieve.features.extractor import ALL_FEATURES, COLD_START_FEATURES
from steamsieve.labeling.bradley_terry import compute_effort_targets
from steamsieve.model.probes import (
    EMBEDDING_PROBE_FEATURES,
    compute_oof_probe_features,
    fit_embedding_probes,
    load_embedding_table,
    make_cv_splits,
    predict_embedding_probes,
    summarize_probe_oof,
)

DEFAULT_MODEL_PATH = MODELS_DIR / "effort_model.joblib"
MODEL_COLD_START_FEATURES = COLD_START_FEATURES + EMBEDDING_PROBE_FEATURES
MODEL_ALL_FEATURES = ALL_FEATURES + EMBEDDING_PROBE_FEATURES


def load_feature_dataframe(
    conn: sqlite3.Connection, item_ids: list[str] | None = None
) -> pd.DataFrame:
    """Load extracted JSON features from SQLite into a numeric DataFrame indexed by item_id."""
    if item_ids is not None:
        if not item_ids:
            return pd.DataFrame(columns=ALL_FEATURES)
        placeholders = ",".join("?" for _ in item_ids)
        rows = conn.execute(
            f"SELECT item_id, features_json FROM item_features WHERE item_id IN ({placeholders})",
            item_ids,
        ).fetchall()
    else:
        rows = conn.execute("SELECT item_id, features_json FROM item_features").fetchall()

    records: list[dict[str, Any]] = []
    index: list[str] = []
    for r in rows:
        feats = json.loads(r["features_json"])
        row_dict = {col: feats.get(col, np.nan) for col in ALL_FEATURES}
        records.append(row_dict)
        index.append(r["item_id"])

    df = pd.DataFrame(records, index=index, columns=ALL_FEATURES)
    return df.apply(pd.to_numeric, errors="coerce")


def _load_item_metadata(
    conn: sqlite3.Connection, item_ids: list[str]
) -> dict[str, dict[str, Any]]:
    if not item_ids:
        return {}
    placeholders = ",".join("?" for _ in item_ids)
    rows = conn.execute(
        f"""
        SELECT
            i.item_id,
            i.title,
            i.publisher_name,
            g.appid,
            a.effort_tier AS anchor_tier,
            COALESCE(r.total_reviews, 0) AS total_reviews
        FROM items i
        LEFT JOIN steam_games g ON g.item_id = i.item_id
        LEFT JOIN anchor_labels a ON a.item_id = i.item_id
        LEFT JOIN steam_reviews_summary r ON r.item_id = i.item_id
        WHERE i.item_id IN ({placeholders})
        """,
        item_ids,
    ).fetchall()
    return {
        r["item_id"]: {
            "appid": r["appid"],
            "title": r["title"] or r["item_id"],
            "publisher_name": r["publisher_name"] or "",
            "anchor_tier": r["anchor_tier"] or "unanchored",
            "total_reviews": int(r["total_reviews"] or 0),
        }
        for r in rows
    }


def _publisher_group_key(item_id: str, publisher_name: str | None) -> str:
    norm = (publisher_name or "").strip().lower()
    return f"pub:{norm}" if norm else f"item:{item_id}"


def _build_lgb_regressor(n_samples: int, random_state: int = 42) -> lgb.LGBMRegressor:
    min_child = max(2, min(12, n_samples // 5))
    num_leaves = max(4, min(31, n_samples // 2))
    n_estimators = 120 if n_samples < 100 else 250
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=num_leaves,
        min_child_samples=min_child,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=random_state,
        verbosity=-1,
    )


def _metric_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cv_strategy: str,
    n_splits: int,
    n_groups: int,
) -> dict[str, Any]:
    if y_true.size == 0 or not np.all(np.isfinite(y_pred)):
        return {
            "cv_mae": None,
            "cv_rmse": None,
            "cv_spearman": None,
            "cv_strategy": cv_strategy,
            "n_splits": n_splits,
            "n_groups": n_groups,
        }
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    rho_val = spearmanr(y_true, y_pred).statistic
    spearman = float(rho_val) if np.isfinite(rho_val) else None
    return {
        "cv_mae": mae,
        "cv_rmse": rmse,
        "cv_spearman": spearman,
        "cv_strategy": cv_strategy,
        "n_splits": n_splits,
        "n_groups": n_groups,
    }


def _prepare_labeled_dataset(
    conn: sqlite3.Connection,
    min_labeled_items: int = 6,
) -> dict[str, Any]:
    targets = compute_effort_targets(conn)
    if len(targets) < min_labeled_items:
        raise ValueError(
            f"Need at least {min_labeled_items} labeled items (via pairwise votes or anchors), "
            f"currently have {len(targets)}. Run `steamsieve label-ui` or `steamsieve anchor` first."
        )

    target_ids = [t.item_id for t in targets]
    df = load_feature_dataframe(conn, target_ids)
    aligned_targets = [t for t in targets if t.item_id in df.index]
    if len(aligned_targets) < min_labeled_items:
        raise ValueError(
            f"Only {len(aligned_targets)} labeled items have extracted features. "
            "Run `steamsieve extract` first."
        )

    ordered_ids = [t.item_id for t in aligned_targets]
    meta_map = _load_item_metadata(conn, ordered_ids)
    groups = [
        _publisher_group_key(iid, meta_map.get(iid, {}).get("publisher_name"))
        for iid in ordered_ids
    ]
    emb_by_kind = load_embedding_table(conn, ordered_ids)

    return {
        "ordered_ids": ordered_ids,
        "targets": aligned_targets,
        "base_df": df.loc[ordered_ids, ALL_FEATURES].copy(),
        "y": np.array([t.score for t in aligned_targets], dtype=np.float64),
        "w": np.array([t.weight for t in aligned_targets], dtype=np.float64),
        "groups": groups,
        "meta_map": meta_map,
        "emb_by_kind": emb_by_kind,
    }


def _run_grouped_cv(dataset: dict[str, Any]) -> dict[str, Any]:
    ordered_ids: list[str] = dataset["ordered_ids"]
    base_df: pd.DataFrame = dataset["base_df"]
    y: np.ndarray = dataset["y"]
    w: np.ndarray = dataset["w"]
    groups: list[str] = dataset["groups"]
    meta_map: dict[str, dict[str, Any]] = dataset["meta_map"]
    emb_by_kind = dataset["emb_by_kind"]

    n = len(ordered_ids)
    splits, cv_strategy, n_groups = make_cv_splits(n, groups=groups)

    if not splits:
        empty = _metric_summary(np.array([]), np.array([]), cv_strategy, 0, n_groups)
        return {
            "full_cv": empty,
            "cold_cv": empty,
            "blended_cv": empty,
            "probe_cv": {},
            "per_tier": [],
            "oof_records": [],
        }

    oof_full = np.full(n, np.nan, dtype=np.float64)
    oof_cold = np.full(n, np.nan, dtype=np.float64)
    oof_blended = np.full(n, np.nan, dtype=np.float64)
    outer_probe_oof = pd.DataFrame(
        np.nan, index=ordered_ids, columns=EMBEDDING_PROBE_FEATURES, dtype=np.float64
    )

    for train_idx, val_idx in splits:
        train_ids = [ordered_ids[i] for i in train_idx]
        val_ids = [ordered_ids[i] for i in val_idx]
        train_groups = [groups[i] for i in train_idx]

        # Leakage-free probe features: inner OOF for train, outer train->val for validation
        inner_train_probes = compute_oof_probe_features(
            emb_by_kind, train_ids, y[train_idx], w[train_idx], groups=train_groups
        )
        outer_probes = fit_embedding_probes(
            emb_by_kind, train_ids, y[train_idx], w[train_idx]
        )
        val_probes = predict_embedding_probes(outer_probes, emb_by_kind, val_ids)
        outer_probe_oof.iloc[val_idx] = val_probes.to_numpy()

        X_tr_full = pd.concat([base_df.iloc[train_idx], inner_train_probes], axis=1)[
            MODEL_ALL_FEATURES
        ]
        X_va_full = pd.concat([base_df.iloc[val_idx], val_probes], axis=1)[
            MODEL_ALL_FEATURES
        ]

        X_tr_cold = X_tr_full[MODEL_COLD_START_FEATURES]
        X_va_cold = X_va_full[MODEL_COLD_START_FEATURES]

        full_model = _build_lgb_regressor(len(train_idx))
        full_model.fit(X_tr_full, y[train_idx], sample_weight=w[train_idx])
        pred_f = np.clip(full_model.predict(X_va_full), 0.0, 100.0)

        cold_model = _build_lgb_regressor(len(train_idx))
        cold_model.fit(X_tr_cold, y[train_idx], sample_weight=w[train_idx])
        pred_c = np.clip(cold_model.predict(X_va_cold), 0.0, 100.0)

        oof_full[val_idx] = pred_f
        oof_cold[val_idx] = pred_c
        for local_k, idx_pos in enumerate(val_idx):
            iid = ordered_ids[idx_pos]
            revs = float(meta_map.get(iid, {}).get("total_reviews", 0))
            alpha = min(max(revs / 20.0, 0.0), 1.0)
            oof_blended[idx_pos] = alpha * pred_f[local_k] + (1.0 - alpha) * pred_c[local_k]

    n_splits = len(splits)
    full_cv = _metric_summary(y, oof_full, cv_strategy, n_splits, n_groups)
    cold_cv = _metric_summary(y, oof_cold, cv_strategy, n_splits, n_groups)
    blended_cv = _metric_summary(y, oof_blended, cv_strategy, n_splits, n_groups)
    probe_cv = summarize_probe_oof(outer_probe_oof, y)

    oof_records: list[dict[str, Any]] = []
    tier_buckets: dict[str, list[int]] = {}
    for i, iid in enumerate(ordered_ids):
        m = meta_map.get(iid, {})
        tier = m.get("anchor_tier", "unanchored")
        tier_buckets.setdefault(tier, []).append(i)
        oof_records.append(
            {
                "item_id": iid,
                "appid": m.get("appid"),
                "title": m.get("title", iid),
                "publisher": m.get("publisher_name", ""),
                "tier": tier,
                "total_reviews": int(m.get("total_reviews", 0)),
                "target": float(y[i]),
                "full_oof": float(oof_full[i]),
                "cold_oof": float(oof_cold[i]),
                "blended_oof": float(oof_blended[i]),
                "full_error": float(oof_full[i] - y[i]),
                "cold_error": float(oof_cold[i] - y[i]),
                "blended_error": float(oof_blended[i] - y[i]),
            }
        )

    tier_order = ["high", "medium", "low", "slop", "unanchored"]
    per_tier: list[dict[str, Any]] = []
    for tier in tier_order:
        idxs = tier_buckets.get(tier)
        if not idxs:
            continue
        arr_idx = np.asarray(idxs, dtype=np.int64)
        per_tier.append(
            {
                "tier": tier,
                "count": len(idxs),
                "mean_target": float(np.mean(y[arr_idx])),
                "full_mean_pred": float(np.mean(oof_full[arr_idx])),
                "full_mae": float(mean_absolute_error(y[arr_idx], oof_full[arr_idx])),
                "cold_mean_pred": float(np.mean(oof_cold[arr_idx])),
                "cold_mae": float(mean_absolute_error(y[arr_idx], oof_cold[arr_idx])),
                "blended_mae": float(mean_absolute_error(y[arr_idx], oof_blended[arr_idx])),
            }
        )

    return {
        "full_cv": full_cv,
        "cold_cv": cold_cv,
        "blended_cv": blended_cv,
        "probe_cv": probe_cv,
        "per_tier": per_tier,
        "oof_records": oof_records,
    }


def evaluate_cv_models(
    conn: sqlite3.Connection,
    min_labeled_items: int = 6,
) -> dict[str, Any]:
    """Run publisher-grouped CV and return overall metrics, per-tier calibration, and OOF misses."""
    dataset = _prepare_labeled_dataset(conn, min_labeled_items=min_labeled_items)
    cv_res = _run_grouped_cv(dataset)
    return {
        "n_labeled": len(dataset["ordered_ids"]),
        "n_groups": len(set(dataset["groups"])),
        **cv_res,
    }


def train_effort_models(
    conn: sqlite3.Connection,
    model_path: Path | None = None,
    min_labeled_items: int = 6,
) -> dict[str, Any]:
    """Train full + cold-start LightGBM models + embedding probes and save the bundle to disk."""
    dataset = _prepare_labeled_dataset(conn, min_labeled_items=min_labeled_items)
    ordered_ids: list[str] = dataset["ordered_ids"]
    base_df: pd.DataFrame = dataset["base_df"]
    y: np.ndarray = dataset["y"]
    w: np.ndarray = dataset["w"]
    groups: list[str] = dataset["groups"]
    emb_by_kind = dataset["emb_by_kind"]

    cv_res = _run_grouped_cv(dataset)

    # Fit final embedding probes on all labeled items (for inference in score.py)
    final_probes = fit_embedding_probes(emb_by_kind, ordered_ids, y, w)

    # Train final LightGBM models using strictly OOF probe features so trees don't overfit in-sample Ridge
    train_oof_probes = compute_oof_probe_features(emb_by_kind, ordered_ids, y, w, groups=groups)
    X_full = pd.concat([base_df, train_oof_probes], axis=1)[MODEL_ALL_FEATURES]
    X_cold = X_full[MODEL_COLD_START_FEATURES]

    full_model = _build_lgb_regressor(len(X_full))
    full_model.fit(X_full, y, sample_weight=w)

    cold_model = _build_lgb_regressor(len(X_cold))
    cold_model.fit(X_cold, y, sample_weight=w)

    importances = sorted(
        zip(MODEL_ALL_FEATURES, full_model.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )

    version = datetime.now(timezone.utc).strftime("lgb-%Y%m%d-%H%M%S")
    artifact = {
        "version": version,
        "full_model": full_model,
        "cold_start_model": cold_model,
        "embedding_probes": final_probes,
        "full_features": MODEL_ALL_FEATURES,
        "cold_start_features": MODEL_COLD_START_FEATURES,
        "n_labeled": len(ordered_ids),
        "n_groups": len(set(groups)),
        "full_cv": cv_res["full_cv"],
        "cold_cv": cv_res["cold_cv"],
        "blended_cv": cv_res["blended_cv"],
        "probe_cv": cv_res["probe_cv"],
        "top_importances": importances[:15],
    }

    dest = model_path or DEFAULT_MODEL_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, dest)
    return {
        "model_path": str(dest),
        "version": version,
        "n_labeled": len(ordered_ids),
        "n_groups": len(set(groups)),
        "active_probes": sorted(final_probes.keys()),
        "full_cv": cv_res["full_cv"],
        "cold_cv": cv_res["cold_cv"],
        "blended_cv": cv_res["blended_cv"],
        "probe_cv": cv_res["probe_cv"],
        "top_importances": importances[:10],
    }
