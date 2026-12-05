"""Leakage-free supervised embedding probes (text + image -> effort score signals)."""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold

from steamsieve.db import unpack_vector

PROBE_SPECS: tuple[tuple[str, str], ...] = (
    ("text_desc", "emb_text_effort_probe"),
    ("img_capsule", "emb_capsule_effort_probe"),
    ("img_screenshot_mean", "emb_screenshot_effort_probe"),
)

EMBEDDING_PROBE_FEATURES: list[str] = [col for _, col in PROBE_SPECS]
PROBE_KINDS: tuple[str, ...] = tuple(kind for kind, _ in PROBE_SPECS)
RIDGE_ALPHAS: tuple[float, ...] = (0.5, 2.0, 10.0, 50.0, 200.0)


def make_cv_splits(
    n_samples: int,
    groups: list[str] | None = None,
    max_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str, int]:
    """Build publisher-grouped CV splits when >=2 groups exist, else KFold."""
    if n_samples < 8:
        n_groups = len(set(groups)) if groups else n_samples
        return [], "none", n_groups

    if groups is not None:
        unique_groups = len(set(groups))
        if unique_groups >= 2:
            n_splits = min(max_splits, max(2, n_samples // 4), unique_groups)
            gkf = GroupKFold(n_splits=n_splits)
            splits = [
                (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                for tr, va in gkf.split(np.arange(n_samples), groups=groups)
            ]
            return splits, "group_kfold_publisher", unique_groups

    n_splits = min(max_splits, max(2, n_samples // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = [
        (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
        for tr, va in kf.split(np.arange(n_samples))
    ]
    n_groups = len(set(groups)) if groups else n_samples
    return splits, "kfold", n_groups


def load_embedding_table(
    conn: sqlite3.Connection, item_ids: list[str] | None = None
) -> dict[str, dict[str, tuple[str, np.ndarray]]]:
    """Load stored embeddings grouped as {kind: {item_id: (model_name, vec)}}."""
    out: dict[str, dict[str, tuple[str, np.ndarray]]] = {kind: {} for kind in PROBE_KINDS}
    kind_placeholders = ",".join("?" for _ in PROBE_KINDS)

    if item_ids is not None:
        if not item_ids:
            return out
        id_placeholders = ",".join("?" for _ in item_ids)
        rows = conn.execute(
            f"""
            SELECT item_id, kind, model_name, dim, vec
            FROM embeddings
            WHERE kind IN ({kind_placeholders})
              AND item_id IN ({id_placeholders})
            """,
            (*PROBE_KINDS, *item_ids),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT item_id, kind, model_name, dim, vec
            FROM embeddings
            WHERE kind IN ({kind_placeholders})
            """,
            PROBE_KINDS,
        ).fetchall()

    for r in rows:
        vec = unpack_vector(r["vec"], r["dim"])
        out[r["kind"]][r["item_id"]] = (r["model_name"], vec)
    return out


def _dominant_model_and_dim(
    kind_map: dict[str, tuple[str, np.ndarray]], item_ids: list[str]
) -> tuple[str, int] | None:
    counts: Counter[tuple[str, int]] = Counter()
    for iid in item_ids:
        entry = kind_map.get(iid)
        if entry is not None:
            model_name, vec = entry
            counts[(model_name, int(vec.size))] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def fit_embedding_probes(
    emb_by_kind: dict[str, dict[str, tuple[str, np.ndarray]]],
    item_ids: list[str],
    y: np.ndarray,
    weights: np.ndarray,
    min_samples: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fit regularized RidgeCV probes on available embeddings for each kind."""
    probes: dict[str, dict[str, Any]] = {}
    for kind, col in PROBE_SPECS:
        kind_map = emb_by_kind.get(kind, {})
        dom = _dominant_model_and_dim(kind_map, item_ids)
        if dom is None:
            continue
        dom_model, dom_dim = dom

        vecs: list[np.ndarray] = []
        y_sub: list[float] = []
        w_sub: list[float] = []
        for idx, iid in enumerate(item_ids):
            entry = kind_map.get(iid)
            if entry is None:
                continue
            model_name, vec = entry
            if model_name == dom_model and int(vec.size) == dom_dim:
                vecs.append(vec)
                y_sub.append(float(y[idx]))
                w_sub.append(float(weights[idx]))

        if len(vecs) < min_samples:
            continue

        X_emb = np.stack(vecs, axis=0).astype(np.float64)
        y_arr = np.asarray(y_sub, dtype=np.float64)
        w_arr = np.asarray(w_sub, dtype=np.float64)

        ridge = RidgeCV(alphas=RIDGE_ALPHAS)
        ridge.fit(X_emb, y_arr, sample_weight=w_arr)
        probes[kind] = {
            "model": ridge,
            "model_name": dom_model,
            "dim": dom_dim,
            "kind": kind,
            "column": col,
            "alpha": float(ridge.alpha_),
            "n_train": len(vecs),
        }
    return probes


def predict_embedding_probes(
    probes: dict[str, dict[str, Any]],
    emb_by_kind: dict[str, dict[str, tuple[str, np.ndarray]]],
    item_ids: list[str],
) -> pd.DataFrame:
    """Predict clipped [0, 100] probe scores for `item_ids` using fitted Ridge probes."""
    df = pd.DataFrame(np.nan, index=item_ids, columns=EMBEDDING_PROBE_FEATURES, dtype=np.float64)
    if not item_ids or not probes:
        return df

    for kind, col in PROBE_SPECS:
        spec = probes.get(kind)
        if not spec:
            continue
        kind_map = emb_by_kind.get(kind, {})
        expected_dim = int(spec["dim"])
        expected_model = spec.get("model_name")
        ridge = spec["model"]

        valid_positions: list[int] = []
        vecs: list[np.ndarray] = []
        for pos, iid in enumerate(item_ids):
            entry = kind_map.get(iid)
            if entry is None:
                continue
            model_name, vec = entry
            if int(vec.size) == expected_dim and (expected_model is None or model_name == expected_model):
                valid_positions.append(pos)
                vecs.append(vec)

        if not vecs:
            continue

        X_emb = np.stack(vecs, axis=0).astype(np.float64)
        preds = np.clip(ridge.predict(X_emb), 0.0, 100.0)
        col_vals = df[col].to_numpy(copy=True)
        col_vals[valid_positions] = preds
        df[col] = col_vals

    return df


def compute_oof_probe_features(
    emb_by_kind: dict[str, dict[str, tuple[str, np.ndarray]]],
    item_ids: list[str],
    y: np.ndarray,
    weights: np.ndarray,
    groups: list[str] | None = None,
) -> pd.DataFrame:
    """Compute strictly out-of-fold probe features so downstream trees don't overfit in-sample Ridge."""
    oof_df = pd.DataFrame(
        np.nan, index=item_ids, columns=EMBEDDING_PROBE_FEATURES, dtype=np.float64
    )
    splits, _, _ = make_cv_splits(len(item_ids), groups=groups)
    if not splits:
        return oof_df

    for tr_idx, va_idx in splits:
        tr_ids = [item_ids[i] for i in tr_idx]
        va_ids = [item_ids[i] for i in va_idx]
        fold_probes = fit_embedding_probes(emb_by_kind, tr_ids, y[tr_idx], weights[tr_idx])
        if not fold_probes:
            continue
        va_preds = predict_embedding_probes(fold_probes, emb_by_kind, va_ids)
        oof_df.iloc[va_idx] = va_preds.to_numpy()

    return oof_df


def summarize_probe_oof(
    probe_oof_df: pd.DataFrame, y: np.ndarray
) -> dict[str, dict[str, float | int | None]]:
    """Compute standalone OOF MAE and Spearman for each embedding probe column."""
    summary: dict[str, dict[str, float | int | None]] = {}
    for _, col in PROBE_SPECS:
        vals = probe_oof_df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(vals)
        n_valid = int(np.sum(mask))
        if n_valid < 4:
            continue
        mae = float(mean_absolute_error(y[mask], vals[mask]))
        rho = spearmanr(y[mask], vals[mask]).statistic
        summary[col] = {
            "n_scored": n_valid,
            "cv_mae": mae,
            "cv_spearman": float(rho) if np.isfinite(rho) else None,
        }
    return summary
