"""Convert pairwise human judgments + anchor labels into calibrated 0-100 effort targets."""

from __future__ import annotations

import random
import sqlite3
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class TargetLabel:
    item_id: str
    score: float  # 0..100
    weight: float  # sample weight based on number of comparisons / anchor confidence
    comparisons: int
    has_anchor: bool


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: float) -> float:
    p_clip = min(max(p, 0.02), 0.98)
    return float(np.log(p_clip / (1.0 - p_clip)))


def compute_effort_targets(
    conn: sqlite3.Connection,
    l2_reg: float = 0.05,
    anchor_strength: float = 2.0,
) -> list[TargetLabel]:
    """Fit a regularized Bradley-Terry model combining pairwise votes and anchor labels."""
    pair_rows = conn.execute(
        "SELECT item_a, item_b, winner FROM pairwise_labels"
    ).fetchall()
    anchor_rows = conn.execute(
        "SELECT item_id, numeric_score FROM anchor_labels"
    ).fetchall()

    anchors: dict[str, float] = {
        r["item_id"]: float(r["numeric_score"]) for r in anchor_rows
    }

    item_set: set[str] = set(anchors.keys())
    comp_counts: Counter[str] = Counter()
    pairs: list[tuple[str, str, float]] = []

    for r in pair_rows:
        a, b, winner = r["item_a"], r["item_b"], r["winner"]
        item_set.add(a)
        item_set.add(b)
        comp_counts[a] += 1
        comp_counts[b] += 1
        if winner == "a":
            pairs.append((a, b, 1.0))
        elif winner == "b":
            pairs.append((a, b, 0.0))
        else:
            pairs.append((a, b, 0.5))

    if not item_set:
        return []

    # Fast path: anchors only
    if not pairs:
        return [
            TargetLabel(
                item_id=iid,
                score=float(np.clip(score, 0.0, 100.0)),
                weight=1.0,
                comparisons=0,
                has_anchor=True,
            )
            for iid, score in sorted(anchors.items())
        ]

    items = sorted(item_set)
    idx_of = {iid: i for i, iid in enumerate(items)}
    n = len(items)

    pair_idx_a = np.array([idx_of[a] for a, _, _ in pairs], dtype=np.int64)
    pair_idx_b = np.array([idx_of[b] for _, b, _ in pairs], dtype=np.int64)
    pair_y = np.array([y for _, _, y in pairs], dtype=np.float64)

    anchor_idx = np.array([idx_of[iid] for iid in anchors], dtype=np.int64)
    anchor_theta = np.array([_logit(score / 100.0) for score in anchors.values()], dtype=np.float64)

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[pair_idx_a] - theta[pair_idx_b]
        # Stable log(1 + exp(diff)) - y * diff
        log1p_exp = np.logaddexp(0.0, diff)
        nll = float(np.sum(log1p_exp - pair_y * diff))

        probs = _sigmoid(diff)
        err = probs - pair_y
        grad = np.zeros(n, dtype=np.float64)
        np.add.at(grad, pair_idx_a, err)
        np.add.at(grad, pair_idx_b, -err)

        # L2 regularization keeps disconnected components well-behaved
        reg_loss = 0.5 * l2_reg * float(np.sum(theta * theta))
        grad += l2_reg * theta

        # Soft anchor calibration pulls absolute scale to 0..100 anchor scores
        anc_loss = 0.0
        if anchor_idx.size > 0:
            anc_diff = theta[anchor_idx] - anchor_theta
            anc_loss = 0.5 * anchor_strength * float(np.sum(anc_diff * anc_diff))
            np.add.at(grad, anchor_idx, anchor_strength * anc_diff)

        return nll + reg_loss + anc_loss, grad

    init_theta = np.zeros(n, dtype=np.float64)
    if anchor_idx.size > 0:
        init_theta[anchor_idx] = anchor_theta

    res = minimize(loss_and_grad, init_theta, jac=True, method="L-BFGS-B")
    theta = res.x

    # If no anchors exist, center theta and scale gently so scores span cleanly inside ~10..90
    if anchor_idx.size == 0:
        theta = theta - float(np.mean(theta))
        std = float(np.std(theta))
        if std > 1e-6:
            theta = theta * (1.3 / std)

    scores = _sigmoid(theta) * 100.0

    results: list[TargetLabel] = []
    for i, iid in enumerate(items):
        comps = comp_counts[iid]
        has_anc = iid in anchors
        # Higher sample weight for items with more comparisons or an explicit anchor
        weight = 1.0 + 0.35 * min(comps, 10) + (0.75 if has_anc else 0.0)
        results.append(
            TargetLabel(
                item_id=iid,
                score=float(np.clip(scores[i], 0.0, 100.0)),
                weight=float(weight),
                comparisons=comps,
                has_anchor=has_anc,
            )
        )
    return results


def pick_next_pair(conn: sqlite3.Connection, rng: random.Random | None = None) -> tuple[str, str] | None:
    """Select an informative next pair of Steam games to compare."""
    r = rng or random.Random()
    rows = conn.execute(
        """
        SELECT i.item_id, p.effort_score
        FROM items i
        JOIN steam_games g ON g.item_id = i.item_id
        LEFT JOIN predictions p ON p.item_id = i.item_id
        WHERE i.platform = 'steam'
        """
    ).fetchall()
    if len(rows) < 2:
        return None

    all_ids = [row["item_id"] for row in rows]
    pred_map = {row["item_id"]: row["effort_score"] for row in rows if row["effort_score"] is not None}

    existing_pairs: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    for pr in conn.execute("SELECT item_a, item_b FROM pairwise_labels").fetchall():
        a, b = pr["item_a"], pr["item_b"]
        existing_pairs.add((a, b))
        existing_pairs.add((b, a))
        counts[a] += 1
        counts[b] += 1

    # Prioritize least-compared items for item A
    sorted_by_count = sorted(all_ids, key=lambda x: (counts[x], r.random()))
    pool_a = sorted_by_count[: max(10, len(sorted_by_count) // 4)]
    item_a = r.choice(pool_a)

    # Candidate B: prefer not-yet-paired, and 50% of the time pick a close predicted score (active learning)
    candidates = [iid for iid in all_ids if iid != item_a and (item_a, iid) not in existing_pairs]
    if not candidates:
        candidates = [iid for iid in all_ids if iid != item_a]

    if item_a in pred_map and r.random() < 0.5:
        scored_cands = [c for c in candidates if c in pred_map]
        if scored_cands:
            target = pred_map[item_a]
            scored_cands.sort(key=lambda c: abs(pred_map[c] - target))
            item_b = r.choice(scored_cands[: max(5, len(scored_cands) // 5)])
            return item_a, item_b

    # Otherwise bias toward under-compared items to build a well-connected graph
    candidates.sort(key=lambda x: (counts[x], r.random()))
    item_b = r.choice(candidates[: max(10, len(candidates) // 3)])
    return item_a, item_b
