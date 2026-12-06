"""Train and evaluate full + cold-start LightGBM earnestness classifiers with publisher-grouped CV."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from steamsieve.config import MODELS_DIR
from steamsieve.db import REJECT_REASONS, parse_reject_reasons
from steamsieve.features.extractor import ALL_FEATURES, COLD_START_FEATURES
from steamsieve.model.probes import (
    EMBEDDING_PROBE_FEATURES,
    compute_oof_probe_features,
    fit_embedding_probes,
    load_embedding_table,
    make_cv_splits,
    predict_embedding_probes,
    summarize_probe_oof,
)

DEFAULT_MODEL_PATH = MODELS_DIR / "earnestness_model.joblib"
DEFAULT_PASS_THRESHOLD = 0.70
DEFAULT_FILTER_THRESHOLD = 0.35
DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80)

MODEL_COLD_START_FEATURES = COLD_START_FEATURES + EMBEDDING_PROBE_FEATURES
MODEL_ALL_FEATURES = ALL_FEATURES + EMBEDDING_PROBE_FEATURES


def probability_to_verdict(
    p_earnest: float,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    filter_threshold: float = DEFAULT_FILTER_THRESHOLD,
) -> str:
    """Map calibrated P(earnest) to sieve verdict: PASS / REVIEW / FILTER."""
    if p_earnest >= pass_threshold:
        return "PASS"
    if p_earnest < filter_threshold:
        return "FILTER"
    return "REVIEW"


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit a monotonic 1D Platt (sigmoid) calibrator on OOF logits."""
    mask = np.isfinite(raw_probs)
    p = np.asarray(raw_probs[mask], dtype=np.float64)
    y = np.asarray(y_true[mask], dtype=np.int64)
    if y.size < 12:
        return {"type": "identity"}
    uniq, counts = np.unique(y, return_counts=True)
    if len(uniq) < 2 or int(np.min(counts)) < 3:
        return {"type": "identity"}

    logits = _probs_to_logits(p).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, max_iter=500)
    lr.fit(logits, y)
    coef = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if not (np.isfinite(coef) and np.isfinite(intercept)) or coef <= 0.05:
        return {"type": "identity"}
    return {"type": "platt", "coef": coef, "intercept": intercept}


def apply_calibrator(calibrator: dict[str, Any] | None, raw_probs: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt calibrator (or identity fallback) to raw probabilities."""
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
    if not calibrator or calibrator.get("type") != "platt":
        return p
    logits = _probs_to_logits(p)
    z = np.clip(float(calibrator["coef"]) * logits + float(calibrator["intercept"]), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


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
            e.label AS earnest_label,
            e.reject_reason,
            COALESCE(r.total_reviews, 0) AS total_reviews
        FROM items i
        LEFT JOIN steam_games g ON g.item_id = i.item_id
        LEFT JOIN earnestness_labels e ON e.item_id = i.item_id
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
            "label": r["earnest_label"] or "unlabeled",
            "reject_reason": r["reject_reason"],
            "total_reviews": int(r["total_reviews"] or 0),
        }
        for r in rows
    }


def _publisher_group_key(item_id: str, publisher_name: str | None) -> str:
    norm = (publisher_name or "").strip().lower()
    return f"pub:{norm}" if norm else f"item:{item_id}"


def _build_lgb_classifier(n_samples: int, random_state: int = 42) -> lgb.LGBMClassifier:
    min_child = max(2, min(12, n_samples // 6))
    num_leaves = max(4, min(23, n_samples // 3))
    n_estimators = 120 if n_samples < 100 else 220
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=num_leaves,
        min_child_samples=min_child,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        class_weight="balanced",
        random_state=random_state,
        verbosity=-1,
    )


def _classification_metric_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cv_strategy: str,
    n_splits: int,
    n_groups: int,
) -> dict[str, Any]:
    if y_true.size == 0 or not np.all(np.isfinite(y_prob)):
        return {
            "roc_auc": None,
            "pr_auc": None,
            "reject_pr_auc": None,
            "brier": None,
            "log_loss": None,
            "cv_strategy": cv_strategy,
            "n_splits": n_splits,
            "n_groups": n_groups,
        }
    y_int = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    has_both = len(np.unique(y_int)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_int, p)) if has_both else None,
        "pr_auc": float(average_precision_score(y_int, p)) if has_both else None,
        "reject_pr_auc": float(average_precision_score(1 - y_int, 1.0 - p)) if has_both else None,
        "brier": float(brier_score_loss(y_int, p)),
        "log_loss": float(log_loss(y_int, p, labels=[0, 1])),
        "cv_strategy": cv_strategy,
        "n_splits": n_splits,
        "n_groups": n_groups,
    }


def _compute_threshold_tradeoffs(
    y_true: np.ndarray,
    full_probs: np.ndarray,
    cold_probs: np.ndarray,
    blended_probs: np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_GRID,
) -> list[dict[str, Any]]:
    y_int = np.asarray(y_true, dtype=np.int64)
    earnest_mask = y_int == 1
    reject_mask = y_int == 0
    n_earnest = int(np.sum(earnest_mask))
    n_reject = int(np.sum(reject_mask))

    rows: list[dict[str, Any]] = []
    for t in thresholds:
        entry: dict[str, Any] = {"threshold": float(t)}
        for prefix, probs in (
            ("full", full_probs),
            ("cold", cold_probs),
            ("blended", blended_probs),
        ):
            hidden = probs < t
            junk_caught = int(np.sum(hidden & reject_mask))
            earnest_hidden = int(np.sum(hidden & earnest_mask))
            total_hidden = int(np.sum(hidden))
            entry[f"{prefix}_junk_caught_rate"] = (
                float(junk_caught / n_reject) if n_reject > 0 else None
            )
            entry[f"{prefix}_earnest_hidden_rate"] = (
                float(earnest_hidden / n_earnest) if n_earnest > 0 else None
            )
            entry[f"{prefix}_filter_precision"] = (
                float(junk_caught / total_hidden) if total_hidden > 0 else None
            )
        rows.append(entry)
    return rows


def _prepare_earnestness_dataset(
    conn: sqlite3.Connection,
    min_labeled_items: int = 8,
) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT item_id, label, reject_reason, source, notes
        FROM earnestness_labels
        ORDER BY item_id
        """
    ).fetchall()

    binary_rows = [r for r in rows if r["label"] in ("earnest", "reject")]
    borderline_rows = [r for r in rows if r["label"] == "borderline"]

    if len(binary_rows) < min_labeled_items:
        raise ValueError(
            f"Need at least {min_labeled_items} binary labeled items ('earnest' or 'reject'), "
            f"currently have {len(binary_rows)}. Run `steamsieve import-seeds` or `steamsieve label` first."
        )

    all_ids = [r["item_id"] for r in rows]
    df = load_feature_dataframe(conn, all_ids)

    aligned_binary = [r for r in binary_rows if r["item_id"] in df.index]
    aligned_borderline = [r for r in borderline_rows if r["item_id"] in df.index]

    if len(aligned_binary) < min_labeled_items:
        raise ValueError(
            f"Only {len(aligned_binary)} binary labeled items have extracted features. "
            "Run `steamsieve extract` first."
        )

    ordered_ids = [r["item_id"] for r in aligned_binary]
    y = np.array([1 if r["label"] == "earnest" else 0 for r in aligned_binary], dtype=np.int64)
    n_earnest = int(np.sum(y == 1))
    n_reject = int(np.sum(y == 0))
    if n_earnest < 2 or n_reject < 2:
        raise ValueError(
            f"Need at least 2 'earnest' and 2 'reject' games with features, "
            f"currently have earnest={n_earnest}, reject={n_reject}."
        )

    borderline_ids = [r["item_id"] for r in aligned_borderline]
    all_aligned_ids = ordered_ids + borderline_ids
    meta_map = _load_item_metadata(conn, all_aligned_ids)
    groups = [
        _publisher_group_key(iid, meta_map.get(iid, {}).get("publisher_name"))
        for iid in ordered_ids
    ]
    emb_by_kind = load_embedding_table(conn, all_aligned_ids)

    return {
        "ordered_ids": ordered_ids,
        "borderline_ids": borderline_ids,
        "base_df": df.loc[ordered_ids, ALL_FEATURES].copy(),
        "borderline_df": (
            df.loc[borderline_ids, ALL_FEATURES].copy()
            if borderline_ids
            else pd.DataFrame(columns=ALL_FEATURES)
        ),
        "y": y,
        "n_earnest": n_earnest,
        "n_reject": n_reject,
        "n_borderline": len(borderline_ids),
        "groups": groups,
        "meta_map": meta_map,
        "emb_by_kind": emb_by_kind,
    }


def _fit_fold_calibrator(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    train_groups: list[str],
) -> dict[str, Any]:
    """Fit a zero-leakage Platt calibrator using inner grouped CV on the outer training fold."""
    inner_splits, _, _ = make_cv_splits(len(y_tr), groups=train_groups, y=y_tr, max_splits=3)
    if not inner_splits or len(y_tr) < 16:
        return {"type": "identity"}

    inner_oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    for itr, iva in inner_splits:
        if len(np.unique(y_tr[itr])) < 2:
            continue
        clf = _build_lgb_classifier(len(itr))
        clf.fit(X_tr.iloc[itr], y_tr[itr])
        inner_oof[iva] = clf.predict_proba(X_tr.iloc[iva])[:, 1]
    return fit_platt_calibrator(inner_oof, y_tr)


def _run_grouped_cv(
    dataset: dict[str, Any],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    filter_threshold: float = DEFAULT_FILTER_THRESHOLD,
) -> dict[str, Any]:
    ordered_ids: list[str] = dataset["ordered_ids"]
    base_df: pd.DataFrame = dataset["base_df"]
    y: np.ndarray = dataset["y"]
    groups: list[str] = dataset["groups"]
    meta_map: dict[str, dict[str, Any]] = dataset["meta_map"]
    emb_by_kind = dataset["emb_by_kind"]

    n = len(ordered_ids)
    splits, cv_strategy, n_groups = make_cv_splits(n, groups=groups, y=y)

    if not splits:
        empty = _classification_metric_summary(
            np.array([], dtype=np.int64), np.array([], dtype=np.float64), cv_strategy, 0, n_groups
        )
        return {
            "full_cv": empty,
            "cold_cv": empty,
            "blended_cv": empty,
            "probe_cv": {},
            "per_reason": [],
            "threshold_tradeoffs": [],
            "oof_records": [],
            "oof_full_raw": np.full(n, np.nan, dtype=np.float64),
            "oof_cold_raw": np.full(n, np.nan, dtype=np.float64),
        }

    oof_full_raw = np.full(n, np.nan, dtype=np.float64)
    oof_cold_raw = np.full(n, np.nan, dtype=np.float64)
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
        y_tr = y[train_idx]
        if len(np.unique(y_tr)) < 2:
            continue

        # Leakage-free probe features: inner OOF for train, outer train->val for validation
        inner_train_probes = compute_oof_probe_features(
            emb_by_kind, train_ids, y_tr, groups=train_groups
        )
        outer_probes = fit_embedding_probes(emb_by_kind, train_ids, y_tr)
        val_probes = predict_embedding_probes(outer_probes, emb_by_kind, val_ids)
        outer_probe_oof.iloc[val_idx] = val_probes.to_numpy()

        X_tr_full = pd.concat([base_df.iloc[train_idx], inner_train_probes], axis=1)[
            MODEL_ALL_FEATURES
        ]
        X_va_full = pd.concat([base_df.iloc[val_idx], val_probes], axis=1)[MODEL_ALL_FEATURES]

        X_tr_cold = X_tr_full[MODEL_COLD_START_FEATURES]
        X_va_cold = X_va_full[MODEL_COLD_START_FEATURES]

        full_model = _build_lgb_classifier(len(train_idx))
        full_model.fit(X_tr_full, y_tr)
        raw_f = np.clip(full_model.predict_proba(X_va_full)[:, 1], 0.0, 1.0)

        cold_model = _build_lgb_classifier(len(train_idx))
        cold_model.fit(X_tr_cold, y_tr)
        raw_c = np.clip(cold_model.predict_proba(X_va_cold)[:, 1], 0.0, 1.0)

        full_cal = _fit_fold_calibrator(X_tr_full, y_tr, train_groups)
        cold_cal = _fit_fold_calibrator(X_tr_cold, y_tr, train_groups)

        pred_f = apply_calibrator(full_cal, raw_f)
        pred_c = apply_calibrator(cold_cal, raw_c)

        oof_full_raw[val_idx] = raw_f
        oof_cold_raw[val_idx] = raw_c
        oof_full[val_idx] = pred_f
        oof_cold[val_idx] = pred_c
        for local_k, idx_pos in enumerate(val_idx):
            iid = ordered_ids[idx_pos]
            revs = float(meta_map.get(iid, {}).get("total_reviews", 0))
            alpha = min(max(revs / 20.0, 0.0), 1.0)
            oof_blended[idx_pos] = alpha * pred_f[local_k] + (1.0 - alpha) * pred_c[local_k]

    n_splits = len(splits)
    full_cv = _classification_metric_summary(y, oof_full, cv_strategy, n_splits, n_groups)
    cold_cv = _classification_metric_summary(y, oof_cold, cv_strategy, n_splits, n_groups)
    blended_cv = _classification_metric_summary(y, oof_blended, cv_strategy, n_splits, n_groups)
    probe_cv = summarize_probe_oof(outer_probe_oof, y)
    threshold_tradeoffs = _compute_threshold_tradeoffs(y, oof_full, oof_cold, oof_blended)

    oof_records: list[dict[str, Any]] = []
    reason_buckets: dict[str, list[int]] = {}
    for i, iid in enumerate(ordered_ids):
        m = meta_map.get(iid, {})
        lbl = m.get("label", "unlabeled")
        reason = m.get("reject_reason")
        reasons_list = parse_reject_reasons(reason, strict=False)
        if lbl == "reject":
            if reasons_list:
                for tag in reasons_list:
                    reason_buckets.setdefault(tag, []).append(i)
            else:
                reason_buckets.setdefault("unspecified", []).append(i)
        oof_records.append(
            {
                "item_id": iid,
                "appid": m.get("appid"),
                "title": m.get("title", iid),
                "publisher": m.get("publisher_name", ""),
                "label": lbl,
                "reject_reason": reason,
                "reject_reasons": reasons_list,
                "total_reviews": int(m.get("total_reviews", 0)),
                "target": float(y[i]),
                "full_oof": float(oof_full[i]),
                "cold_oof": float(oof_cold[i]),
                "blended_oof": float(oof_blended[i]),
                "full_error": float(oof_full[i] - y[i]),
                "cold_error": float(oof_cold[i] - y[i]),
                "blended_error": float(oof_blended[i] - y[i]),
                "verdict": probability_to_verdict(
                    float(oof_blended[i]), pass_threshold, filter_threshold
                ),
            }
        )

    reason_order = [*REJECT_REASONS, "unspecified"]
    per_reason: list[dict[str, Any]] = []
    for reason in reason_order:
        idxs = reason_buckets.get(reason)
        if not idxs:
            continue
        arr_idx = np.asarray(idxs, dtype=np.int64)
        f_vals = oof_full[arr_idx]
        c_vals = oof_cold[arr_idx]
        b_vals = oof_blended[arr_idx]
        per_reason.append(
            {
                "reason": reason,
                "count": len(idxs),
                "full_mean_p": float(np.mean(f_vals)),
                "cold_mean_p": float(np.mean(c_vals)),
                "full_caught_rate": float(np.mean(f_vals < filter_threshold)),
                "full_flagged_rate": float(np.mean(f_vals < pass_threshold)),
                "cold_caught_rate": float(np.mean(c_vals < filter_threshold)),
                "cold_flagged_rate": float(np.mean(c_vals < pass_threshold)),
                "blended_caught_rate": float(np.mean(b_vals < filter_threshold)),
                "blended_flagged_rate": float(np.mean(b_vals < pass_threshold)),
            }
        )

    return {
        "full_cv": full_cv,
        "cold_cv": cold_cv,
        "blended_cv": blended_cv,
        "probe_cv": probe_cv,
        "per_reason": per_reason,
        "threshold_tradeoffs": threshold_tradeoffs,
        "oof_records": oof_records,
        "oof_full_raw": oof_full_raw,
        "oof_cold_raw": oof_cold_raw,
    }


def _fit_final_models(
    dataset: dict[str, Any],
    cv_res: dict[str, Any],
) -> dict[str, Any]:
    ordered_ids: list[str] = dataset["ordered_ids"]
    base_df: pd.DataFrame = dataset["base_df"]
    y: np.ndarray = dataset["y"]
    groups: list[str] = dataset["groups"]
    emb_by_kind = dataset["emb_by_kind"]

    # Fit final embedding probes on all binary-labeled items (for inference in score.py)
    final_probes = fit_embedding_probes(emb_by_kind, ordered_ids, y)

    # Train final LightGBM models using strictly OOF probe features so trees don't overfit probes
    train_oof_probes = compute_oof_probe_features(emb_by_kind, ordered_ids, y, groups=groups)
    X_full = pd.concat([base_df, train_oof_probes], axis=1)[MODEL_ALL_FEATURES]
    X_cold = X_full[MODEL_COLD_START_FEATURES]

    full_model = _build_lgb_classifier(len(X_full))
    full_model.fit(X_full, y)

    cold_model = _build_lgb_classifier(len(X_cold))
    cold_model.fit(X_cold, y)

    # Calibrate on strictly out-of-fold raw probabilities from grouped CV
    full_calibrator = fit_platt_calibrator(cv_res["oof_full_raw"], y)
    cold_calibrator = fit_platt_calibrator(cv_res["oof_cold_raw"], y)

    return {
        "full_model": full_model,
        "cold_start_model": cold_model,
        "full_calibrator": full_calibrator,
        "cold_calibrator": cold_calibrator,
        "embedding_probes": final_probes,
    }


def _score_borderline_items(
    dataset: dict[str, Any],
    fitted: dict[str, Any],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    filter_threshold: float = DEFAULT_FILTER_THRESHOLD,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    borderline_ids: list[str] = dataset["borderline_ids"]
    if not borderline_ids:
        return None, []

    b_df: pd.DataFrame = dataset["borderline_df"]
    emb_by_kind = dataset["emb_by_kind"]
    meta_map = dataset["meta_map"]

    b_probes = predict_embedding_probes(fitted["embedding_probes"], emb_by_kind, borderline_ids)
    X_full = pd.concat([b_df, b_probes], axis=1)[MODEL_ALL_FEATURES]
    X_cold = X_full[MODEL_COLD_START_FEATURES]

    raw_f = fitted["full_model"].predict_proba(X_full)[:, 1]
    raw_c = fitted["cold_start_model"].predict_proba(X_cold)[:, 1]
    p_full = apply_calibrator(fitted["full_calibrator"], raw_f)
    p_cold = apply_calibrator(fitted["cold_calibrator"], raw_c)

    records: list[dict[str, Any]] = []
    verdict_counts = {"PASS": 0, "REVIEW": 0, "FILTER": 0}
    for i, iid in enumerate(borderline_ids):
        m = meta_map.get(iid, {})
        revs = float(m.get("total_reviews", 0))
        alpha = min(max(revs / 20.0, 0.0), 1.0)
        p_blend = float(alpha * p_full[i] + (1.0 - alpha) * p_cold[i])
        verdict = probability_to_verdict(p_blend, pass_threshold, filter_threshold)
        verdict_counts[verdict] += 1
        records.append(
            {
                "item_id": iid,
                "appid": m.get("appid"),
                "title": m.get("title", iid),
                "publisher": m.get("publisher_name", ""),
                "reject_reason": m.get("reject_reason"),
                "full_p": float(p_full[i]),
                "cold_p": float(p_cold[i]),
                "blended_p": p_blend,
                "verdict": verdict,
            }
        )

    summary = {
        "count": len(borderline_ids),
        "full_mean_p": float(np.mean(p_full)),
        "cold_mean_p": float(np.mean(p_cold)),
        "blended_mean_p": float(np.mean([r["blended_p"] for r in records])),
        "pass_count": verdict_counts["PASS"],
        "review_count": verdict_counts["REVIEW"],
        "filter_count": verdict_counts["FILTER"],
    }
    return summary, records


def evaluate_cv_models(
    conn: sqlite3.Connection,
    min_labeled_items: int = 8,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    filter_threshold: float = DEFAULT_FILTER_THRESHOLD,
) -> dict[str, Any]:
    """Run publisher-grouped CV and return AUC/PR-AUC, per-reason recall, and threshold tradeoffs."""
    dataset = _prepare_earnestness_dataset(conn, min_labeled_items=min_labeled_items)
    cv_res = _run_grouped_cv(
        dataset, pass_threshold=pass_threshold, filter_threshold=filter_threshold
    )

    borderline_summary = None
    borderline_records: list[dict[str, Any]] = []
    if dataset["borderline_ids"]:
        fitted = _fit_final_models(dataset, cv_res)
        borderline_summary, borderline_records = _score_borderline_items(
            dataset, fitted, pass_threshold=pass_threshold, filter_threshold=filter_threshold
        )

    return {
        "n_labeled": len(dataset["ordered_ids"]),
        "n_earnest": dataset["n_earnest"],
        "n_reject": dataset["n_reject"],
        "n_borderline": dataset["n_borderline"],
        "n_groups": len(set(dataset["groups"])),
        "pass_threshold": pass_threshold,
        "filter_threshold": filter_threshold,
        "full_cv": cv_res["full_cv"],
        "cold_cv": cv_res["cold_cv"],
        "blended_cv": cv_res["blended_cv"],
        "probe_cv": cv_res["probe_cv"],
        "per_reason": cv_res["per_reason"],
        "threshold_tradeoffs": cv_res["threshold_tradeoffs"],
        "borderline_summary": borderline_summary,
        "borderline_records": borderline_records,
        "oof_records": cv_res["oof_records"],
    }


def train_earnestness_models(
    conn: sqlite3.Connection,
    model_path: Path | None = None,
    min_labeled_items: int = 8,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    filter_threshold: float = DEFAULT_FILTER_THRESHOLD,
) -> dict[str, Any]:
    """Train calibrated full + cold-start LightGBM earnestness classifiers and save artifact."""
    dataset = _prepare_earnestness_dataset(conn, min_labeled_items=min_labeled_items)
    cv_res = _run_grouped_cv(
        dataset, pass_threshold=pass_threshold, filter_threshold=filter_threshold
    )
    fitted = _fit_final_models(dataset, cv_res)

    full_model = fitted["full_model"]
    importances = sorted(
        zip(MODEL_ALL_FEATURES, full_model.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )

    version = datetime.now(timezone.utc).strftime("lgb-cls-%Y%m%d-%H%M%S")
    artifact = {
        "version": version,
        "task": "earnestness_classification",
        "full_model": full_model,
        "cold_start_model": fitted["cold_start_model"],
        "full_calibrator": fitted["full_calibrator"],
        "cold_calibrator": fitted["cold_calibrator"],
        "embedding_probes": fitted["embedding_probes"],
        "full_features": MODEL_ALL_FEATURES,
        "cold_start_features": MODEL_COLD_START_FEATURES,
        "pass_threshold": float(pass_threshold),
        "filter_threshold": float(filter_threshold),
        "n_labeled": len(dataset["ordered_ids"]),
        "n_earnest": dataset["n_earnest"],
        "n_reject": dataset["n_reject"],
        "n_borderline": dataset["n_borderline"],
        "n_groups": len(set(dataset["groups"])),
        "full_cv": cv_res["full_cv"],
        "cold_cv": cv_res["cold_cv"],
        "blended_cv": cv_res["blended_cv"],
        "probe_cv": cv_res["probe_cv"],
        "per_reason": cv_res["per_reason"],
        "top_importances": importances[:15],
    }

    dest = model_path or DEFAULT_MODEL_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, dest)
    return {
        "model_path": str(dest),
        "version": version,
        "n_labeled": len(dataset["ordered_ids"]),
        "n_earnest": dataset["n_earnest"],
        "n_reject": dataset["n_reject"],
        "n_borderline": dataset["n_borderline"],
        "n_groups": len(set(dataset["groups"])),
        "active_probes": sorted(fitted["embedding_probes"].keys()),
        "full_calibrator": fitted["full_calibrator"].get("type", "identity"),
        "cold_calibrator": fitted["cold_calibrator"].get("type", "identity"),
        "full_cv": cv_res["full_cv"],
        "cold_cv": cv_res["cold_cv"],
        "blended_cv": cv_res["blended_cv"],
        "probe_cv": cv_res["probe_cv"],
        "per_reason": cv_res["per_reason"],
        "top_importances": importances[:10],
    }


# Backwards-compatible alias
train_effort_models = train_earnestness_models
