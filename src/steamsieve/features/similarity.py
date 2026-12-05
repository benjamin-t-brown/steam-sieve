"""Cross-catalog nearest-neighbor similarity metrics to detect clones and template flips."""

from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np

from steamsieve.db import load_embeddings

RECENT_WINDOW_SEC = 180 * 86400  # +/- 180 days


def compute_catalog_similarity(conn: sqlite3.Connection) -> dict[str, dict[str, float | None]]:
    """Compute cross-game text & visual similarity metrics for all items in the DB."""
    rows = conn.execute(
        "SELECT item_id, publisher_name, release_ts FROM items"
    ).fetchall()
    meta: dict[str, dict[str, Any]] = {
        r["item_id"]: {
            "publisher": (r["publisher_name"] or "").strip().lower(),
            "release_ts": r["release_ts"],
        }
        for r in rows
    }

    out: dict[str, dict[str, float | None]] = {
        item_id: {
            "max_other_pub_text_sim_recent": None,
            "max_other_pub_img_sim_recent": None,
            "max_same_pub_img_sim": None,
        }
        for item_id in meta
    }

    _fill_similarity_for_kind(
        conn,
        kind="text_desc",
        meta=meta,
        out=out,
        other_recent_key="max_other_pub_text_sim_recent",
        same_pub_key=None,
    )
    _fill_similarity_for_kind(
        conn,
        kind="img_screenshot_mean",
        meta=meta,
        out=out,
        other_recent_key="max_other_pub_img_sim_recent",
        same_pub_key="max_same_pub_img_sim",
    )
    return out


def _fill_similarity_for_kind(
    conn: sqlite3.Connection,
    kind: str,
    meta: dict[str, dict[str, Any]],
    out: dict[str, dict[str, float | None]],
    other_recent_key: str,
    same_pub_key: str | None,
) -> None:
    emb_map = load_embeddings(conn, kind)
    item_ids = [iid for iid in emb_map if iid in meta]
    if len(item_ids) < 2:
        return

    # Group by dimension in case models were mixed during experimentation
    by_dim: dict[int, list[str]] = {}
    for iid in item_ids:
        by_dim.setdefault(int(emb_map[iid].size), []).append(iid)

    for dim_ids in by_dim.values():
        if len(dim_ids) < 2:
            continue
        mat = np.stack([emb_map[iid] for iid in dim_ids], axis=0).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        mat = mat / norms

        pubs = [meta[iid]["publisher"] for iid in dim_ids]
        rel_ts = [meta[iid]["release_ts"] for iid in dim_ids]

        # Chunked matrix multiply keeps memory bounded even on 50k+ items
        chunk = 512
        for start in range(0, len(dim_ids), chunk):
            end = min(start + chunk, len(dim_ids))
            sims = mat[start:end] @ mat.T  # (batch, N)
            for local_i, i in enumerate(range(start, end)):
                iid = dim_ids[i]
                pub_i = pubs[i]
                ts_i = rel_ts[i]
                row_sims = sims[local_i]

                best_other_recent: float | None = None
                best_same_pub: float | None = None

                for j, sim_val in enumerate(row_sims):
                    if i == j:
                        continue
                    val = float(sim_val)
                    pub_j = pubs[j]
                    same_pub = bool(pub_i and pub_j and pub_i == pub_j)

                    if same_pub:
                        if same_pub_key and (best_same_pub is None or val > best_same_pub):
                            best_same_pub = val
                    else:
                        ts_j = rel_ts[j]
                        is_recent = (
                            ts_i is None
                            or ts_j is None
                            or abs(int(ts_i) - int(ts_j)) <= RECENT_WINDOW_SEC
                        )
                        if is_recent and (best_other_recent is None or val > best_other_recent):
                            best_other_recent = val

                out[iid][other_recent_key] = best_other_recent
                if same_pub_key:
                    out[iid][same_pub_key] = best_same_pub
