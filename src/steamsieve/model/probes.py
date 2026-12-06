"""Leakage-free supervised embedding probes (text + image -> P(earnest) signals)."""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from steamsieve.db import unpack_vector

PROBE_SPECS: tuple[tuple[str, str], ...] = (
    ("text_desc", "emb_text_earnest_probe"),
    ("img_capsule", "emb_capsule_earnest_probe"),
    ("img_screenshot_mean", "emb_screenshot_earnest_probe"),
)

EMBEDDING_PROBE_FEATURES: list[str] = [col for _, col in PROBE_SPECS]
PROBE_KINDS: tuple[str, ...] = tuple(kind for kind, _ in PROBE_SPECS)
LOGREG_CS: tuple[float, ...] = (0.05, 0.25, 1.0, 4.0, 16.0)


def make_cv_splits(
    n_samples: int,
    groups: list[str] | None = None,
    y: np.ndarray | None = None,
    max_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str, int]:
    """Build publisher-grouped stratified CV splits when possible, else GroupKFold/KFold."""
    n_groups = len(set(groups)) if groups else n_samples
    if n_samples < 6:
        return [], "none", n_groups

    y_int: np.ndarray | None = None
    has_two_classes = False
    if y is not None and len(y) == n_samples:
        y_int = np.asarray(y, dtype=np.int64)
        uniq = np.unique(y_int)
        has_two_classes = len(uniq) == 2

    if groups is not None:
        unique_groups = len(set(groups))
        if unique_groups >= 2:
            if has_two_classes and y_int is not None:
                pos_groups = len({g for g, yi in zip(groups, y_int) if yi == 1})
                neg_groups = len({g for g, yi in zip(groups, y_int) if yi == 0})
                min_cls_groups = min(pos_groups, neg_groups)
                if min_cls_groups >= 2:
                    n_splits = min(max_splits, min_cls_groups, max(2, n_samples // 4))
                    for k in range(n_splits, 1, -1):
                        sgkf = StratifiedGroupKFold(
                            n_splits=k, shuffle=True, random_state=random_state
                        )
                        raw_splits = [
                            (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                            for tr, va in sgkf.split(np.arange(n_samples), y_int, groups=groups)
                        ]
                        if all(len(np.unique(y_int[tr])) == 2 for tr, _ in raw_splits):
                            return raw_splits, "stratified_group_kfold_publisher", unique_groups
                # If a class lives in only 1 publisher group, grouped CV cannot keep both
                # classes in every training fold; fall through to StratifiedKFold below.
            else:
                n_splits = min(max_splits, max(2, n_samples // 4), unique_groups)
                gkf = GroupKFold(n_splits=n_splits)
                splits = [
                    (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                    for tr, va in gkf.split(np.arange(n_samples), groups=groups)
                ]
                return splits, "group_kfold_publisher", unique_groups

    if has_two_classes and y_int is not None:
        _, counts = np.unique(y_int, return_counts=True)
        min_count = int(np.min(counts))
        if min_count >= 2:
            n_splits = min(max_splits, min_count, max(2, n_samples // 4))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = [
                (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                for tr, va in skf.split(np.arange(n_samples), y_int)
            ]
            return splits, "stratified_kfold", n_groups

    n_splits = min(max_splits, max(2, n_samples // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = [
        (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
        for tr, va in kf.split(np.arange(n_samples))
    ]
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
    weights: np.ndarray | None = None,
    min_samples: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fit regularized binary logistic regression probes on available embeddings for each kind."""
    probes: dict[str, dict[str, Any]] = {}
    for kind, col in PROBE_SPECS:
        kind_map = emb_by_kind.get(kind, {})
        dom = _dominant_model_and_dim(kind_map, item_ids)
        if dom is None:
            continue
        dom_model, dom_dim = dom

        vecs: list[np.ndarray] = []
        y_sub: list[int] = []
        w_sub: list[float] = []
        for idx, iid in enumerate(item_ids):
            entry = kind_map.get(iid)
            if entry is None:
                continue
            model_name, vec = entry
            if model_name == dom_model and int(vec.size) == dom_dim:
                vecs.append(vec)
                y_sub.append(int(y[idx]))
                w_sub.append(1.0 if weights is None else float(weights[idx]))

        if len(vecs) < min_samples:
            continue

        y_arr = np.asarray(y_sub, dtype=np.int64)
        uniq, counts = np.unique(y_arr, return_counts=True)
        if len(uniq) < 2 or int(np.min(counts)) < 2:
            continue

        X_emb = np.stack(vecs, axis=0).astype(np.float64)
        w_arr = np.asarray(w_sub, dtype=np.float64)
        min_cls = int(np.min(counts))

        if min_cls >= 3:
            inner_cv = min(5, min_cls)
            clf_kwargs: dict[str, Any] = {
                "Cs": list(LOGREG_CS),
                "cv": inner_cv,
                "scoring": "neg_log_loss",
                "max_iter": 1000,
                "random_state": 42,
            }
            import inspect

            sig_params = inspect.signature(LogisticRegressionCV).parameters
            if "l1_ratios" in sig_params:
                clf_kwargs["l1_ratios"] = (0.0,)
            if "use_legacy_attributes" in sig_params:
                clf_kwargs["use_legacy_attributes"] = False
            clf: Any = LogisticRegressionCV(**clf_kwargs)
            clf.fit(X_emb, y_arr, sample_weight=w_arr)
            chosen_c = float(np.asarray(clf.C_).ravel()[0])
        else:
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf.fit(X_emb, y_arr, sample_weight=w_arr)
            chosen_c = 1.0

        probes[kind] = {
            "model": clf,
            "model_name": dom_model,
            "dim": dom_dim,
            "kind": kind,
            "column": col,
            "C": chosen_c,
            "n_train": len(vecs),
        }
    return probes


def predict_embedding_probes(
    probes: dict[str, dict[str, Any]],
    emb_by_kind: dict[str, dict[str, tuple[str, np.ndarray]]],
    item_ids: list[str],
) -> pd.DataFrame:
    """Predict calibrated P(earnest) probe probabilities in [0, 1] for `item_ids`."""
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
        clf = spec["model"]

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
        probs = np.clip(clf.predict_proba(X_emb)[:, 1], 0.0, 1.0)
        col_vals = df[col].to_numpy(copy=True)
        col_vals[valid_positions] = probs
        df[col] = col_vals

    return df


def compute_oof_probe_features(
    emb_by_kind: dict[str, dict[str, tuple[str, np.ndarray]]],
    item_ids: list[str],
    y: np.ndarray,
    weights: np.ndarray | None = None,
    groups: list[str] | None = None,
) -> pd.DataFrame:
    """Compute strictly out-of-fold probe features so downstream trees don't overfit probes."""
    oof_df = pd.DataFrame(
        np.nan, index=item_ids, columns=EMBEDDING_PROBE_FEATURES, dtype=np.float64
    )
    splits, _, _ = make_cv_splits(len(item_ids), groups=groups, y=y)
    if not splits:
        return oof_df

    for tr_idx, va_idx in splits:
        tr_ids = [item_ids[i] for i in tr_idx]
        va_ids = [item_ids[i] for i in va_idx]
        tr_w = None if weights is None else weights[tr_idx]
        fold_probes = fit_embedding_probes(emb_by_kind, tr_ids, y[tr_idx], tr_w)
        if not fold_probes:
            continue
        va_preds = predict_embedding_probes(fold_probes, emb_by_kind, va_ids)
        oof_df.iloc[va_idx] = va_preds.to_numpy()

    return oof_df


def summarize_probe_oof(
    probe_oof_df: pd.DataFrame, y: np.ndarray
) -> dict[str, dict[str, float | int | None]]:
    """Compute standalone OOF ROC-AUC, PR-AUC (earnest & reject), and Brier for each probe."""
    summary: dict[str, dict[str, float | int | None]] = {}
    y_int = np.asarray(y, dtype=np.int64)
    for _, col in PROBE_SPECS:
        vals = probe_oof_df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(vals)
        n_valid = int(np.sum(mask))
        if n_valid < 4:
            continue
        y_m = y_int[mask]
        p_m = np.clip(vals[mask], 0.0, 1.0)
        has_both = len(np.unique(y_m)) == 2
        summary[col] = {
            "n_scored": n_valid,
            "roc_auc": float(roc_auc_score(y_m, p_m)) if has_both else None,
            "pr_auc": float(average_precision_score(y_m, p_m)) if has_both else None,
            "reject_pr_auc": float(average_precision_score(1 - y_m, 1.0 - p_m)) if has_both else None,
            "brier": float(brier_score_loss(y_m, p_m)),
        }
    return summary
