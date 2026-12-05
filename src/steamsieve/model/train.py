"""Train full and cold-start LightGBM effort estimators from calibrated human labels."""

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
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from steamsieve.config import MODELS_DIR
from steamsieve.features.extractor import ALL_FEATURES, COLD_START_FEATURES
from steamsieve.labeling.bradley_terry import compute_effort_targets

DEFAULT_MODEL_PATH = MODELS_DIR / "effort_model.joblib"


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


def _evaluate_cv(
    X: pd.DataFrame, y: np.ndarray, weights: np.ndarray
) -> dict[str, float | None]:
    n = len(X)
    if n < 8:
        return {"cv_mae": None, "cv_spearman": None}

    n_splits = min(5, max(2, n // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(n, dtype=np.float64)

    for train_idx, val_idx in kf.split(X):
        model = _build_lgb_regressor(len(train_idx))
        model.fit(
            X.iloc[train_idx],
            y[train_idx],
            sample_weight=weights[train_idx],
        )
        oof[val_idx] = np.clip(model.predict(X.iloc[val_idx]), 0.0, 100.0)

    mae = float(mean_absolute_error(y, oof))
    rho_val = spearmanr(y, oof).statistic
    spearman = float(rho_val) if np.isfinite(rho_val) else None
    return {"cv_mae": mae, "cv_spearman": spearman}


def train_effort_models(
    conn: sqlite3.Connection,
    model_path: Path | None = None,
    min_labeled_items: int = 6,
) -> dict[str, Any]:
    """Train full + cold-start LightGBM models and save the bundle to disk."""
    targets = compute_effort_targets(conn)
    if len(targets) < min_labeled_items:
        raise ValueError(
            f"Need at least {min_labeled_items} labeled items (via pairwise votes or anchors), "
            f"currently have {len(targets)}. Run `steamsieve label-ui` or `steamsieve anchor` first."
        )

    target_ids = [t.item_id for t in targets]
    df = load_feature_dataframe(conn, target_ids)
    # Keep only items that have extracted features
    aligned_targets = [t for t in targets if t.item_id in df.index]
    if len(aligned_targets) < min_labeled_items:
        raise ValueError(
            f"Only {len(aligned_targets)} labeled items have extracted features. "
            "Run `steamsieve extract` first."
        )

    ordered_ids = [t.item_id for t in aligned_targets]
    X_full = df.loc[ordered_ids, ALL_FEATURES]
    X_cold = df.loc[ordered_ids, COLD_START_FEATURES]
    y = np.array([t.score for t in aligned_targets], dtype=np.float64)
    w = np.array([t.weight for t in aligned_targets], dtype=np.float64)

    full_cv = _evaluate_cv(X_full, y, w)
    cold_cv = _evaluate_cv(X_cold, y, w)

    full_model = _build_lgb_regressor(len(X_full))
    full_model.fit(X_full, y, sample_weight=w)

    cold_model = _build_lgb_regressor(len(X_cold))
    cold_model.fit(X_cold, y, sample_weight=w)

    importances = sorted(
        zip(ALL_FEATURES, full_model.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )

    version = datetime.now(timezone.utc).strftime("lgb-%Y%m%d-%H%M%S")
    artifact = {
        "version": version,
        "full_model": full_model,
        "cold_start_model": cold_model,
        "full_features": ALL_FEATURES,
        "cold_start_features": COLD_START_FEATURES,
        "n_labeled": len(aligned_targets),
        "full_cv": full_cv,
        "cold_cv": cold_cv,
        "top_importances": importances[:15],
    }

    dest = model_path or DEFAULT_MODEL_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, dest)
    return {
        "model_path": str(dest),
        "version": version,
        "n_labeled": len(aligned_targets),
        "full_cv": full_cv,
        "cold_cv": cold_cv,
        "top_importances": importances[:10],
    }
