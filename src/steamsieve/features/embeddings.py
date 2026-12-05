"""Local text and image embedding backends (SentenceTransformers/CLIP + fast CPU fallback)."""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from typing import Iterable

import httpx
import numpy as np
from PIL import Image, ImageFilter
from sklearn.feature_extraction.text import HashingVectorizer

from steamsieve.config import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_TEXT_MODEL,
    HTTP_TIMEOUT_SEC,
    MEDIA_CACHE_DIR,
    STEAM_IMAGE_DELAY_SEC,
    USER_AGENT,
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def compute_image_entropy(img: Image.Image) -> float:
    """Compute a simple visual complexity/detail metric (color + edge energy)."""
    rgb = img.convert("RGB").resize((128, 72))
    gray = rgb.convert("L")
    hist = np.array(gray.histogram(), dtype=np.float64)
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 0]
    shannon = float(-np.sum(probs * np.log2(probs)))  # 0..8

    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    edge_mean = float(np.mean(edges))
    return float(0.6 * (shannon / 8.0) + 0.4 * min(edge_mean * 4.0, 1.0))


def _fast_image_vector(img: Image.Image) -> np.ndarray:
    """Deterministic 128-dim perceptual + color-histogram + edge-grid image descriptor (CPU fast)."""
    rgb = img.convert("RGB").resize((64, 36))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    # 3x16 = 48 RGB histogram bins
    hists = [np.histogram(arr[:, :, c], bins=16, range=(0.0, 1.0))[0] for c in range(3)]
    hist_vec = np.concatenate(hists).astype(np.float32)
    hist_vec = hist_vec / max(float(hist_vec.sum()), 1.0)

    # 4x4 spatial mean RGB = 48 dims
    grid_h = np.array_split(arr, 4, axis=0)
    spatial = []
    for row in grid_h:
        for cell in np.array_split(row, 4, axis=1):
            spatial.append(cell.mean(axis=(0, 1)))
    spatial_vec = np.concatenate(spatial).astype(np.float32)

    # 4x4 spatial edge density + std = 32 dims
    gray = np.asarray(rgb.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    edge_feats = []
    for row in np.array_split(gray, 4, axis=0):
        for cell in np.array_split(row, 4, axis=1):
            edge_feats.extend([float(cell.mean()), float(cell.std())])
    edge_vec = np.array(edge_feats, dtype=np.float32)

    return _l2_normalize(np.concatenate([hist_vec, spatial_vec, edge_vec]))


class EmbeddingBackend:
    """Unified interface for local text and image embeddings."""

    def __init__(
        self,
        backend: str = "auto",
        text_model_name: str = DEFAULT_TEXT_MODEL,
        image_model_name: str = DEFAULT_IMAGE_MODEL,
    ) -> None:
        self.requested_backend = backend
        self.text_model_name = text_model_name
        self.image_model_name = image_model_name
        self._text_model = None
        self._image_model = None
        self._hashing = HashingVectorizer(
            n_features=256, alternate_sign=True, ngram_range=(1, 2), norm="l2"
        )
        self.mode = self._resolve_mode(backend)

    def _resolve_mode(self, backend: str) -> str:
        if backend == "fast":
            return "fast"
        try:
            import sentence_transformers  # noqa: F401

            return "neural"
        except ImportError:
            if backend == "neural":
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install -e '.[embeddings]'"
                )
            return "fast"

    @property
    def active_text_model_name(self) -> str:
        return self.text_model_name if self.mode == "neural" else "fast-hashing-256"

    @property
    def active_image_model_name(self) -> str:
        return self.image_model_name if self.mode == "neural" else "fast-perceptual-128"

    def _ensure_text_model(self) -> None:
        if self.mode == "neural" and self._text_model is None:
            from sentence_transformers import SentenceTransformer

            self._text_model = SentenceTransformer(self.text_model_name, device="cpu")

    def _ensure_image_model(self) -> None:
        if self.mode == "neural" and self._image_model is None:
            from sentence_transformers import SentenceTransformer

            self._image_model = SentenceTransformer(self.image_model_name, device="cpu")

    def embed_texts(self, texts: Iterable[str]) -> list[np.ndarray]:
        text_list = [t or "" for t in texts]
        if not text_list:
            return []
        if self.mode == "neural":
            self._ensure_text_model()
            vecs = self._text_model.encode(
                text_list, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            return [np.asarray(v, dtype=np.float32) for v in vecs]

        mat = self._hashing.transform(text_list).toarray().astype(np.float32)
        return [_l2_normalize(row) for row in mat]

    def embed_images(self, images: list[Image.Image]) -> list[np.ndarray]:
        if not images:
            return []
        if self.mode == "neural":
            self._ensure_image_model()
            rgb_imgs = [img.convert("RGB") for img in images]
            vecs = self._image_model.encode(
                rgb_imgs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            return [np.asarray(v, dtype=np.float32) for v in vecs]

        return [_fast_image_vector(img) for img in images]


def download_image_cached(
    url: str,
    cache_subdir: str,
    client: httpx.Client | None = None,
    cache_root: Path | None = None,
) -> Image.Image | None:
    """Download and cache an image thumbnail locally, returning a PIL Image."""
    if not url:
        return None
    root = (cache_root or MEDIA_CACHE_DIR) / cache_subdir
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    dest = root / f"{digest}.jpg"

    if dest.exists():
        try:
            with Image.open(dest) as im:
                return im.convert("RGB")
        except Exception:
            dest.unlink(missing_ok=True)

    owns = client is None
    http = client or httpx.Client(
        timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )
    try:
        resp = http.get(url)
        if resp.status_code != 200:
            return None
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.thumbnail((640, 360))
        img.save(dest, format="JPEG", quality=85)
        time.sleep(STEAM_IMAGE_DELAY_SEC)
        return img
    except Exception:
        return None
    finally:
        if owns:
            http.close()


def compute_visual_coherence(
    capsule_vec: np.ndarray | None,
    screenshot_vecs: list[np.ndarray],
) -> dict[str, float | None]:
    """Compute capsule-to-screenshot similarity and intra-game screenshot diversity."""
    result: dict[str, float | None] = {
        "capsule_screenshot_cosine": None,
        "screenshot_diversity": None,
    }
    if not screenshot_vecs:
        return result

    ss_mat = np.stack([_l2_normalize(v) for v in screenshot_vecs], axis=0)
    mean_ss = _l2_normalize(ss_mat.mean(axis=0))

    if capsule_vec is not None and capsule_vec.size == mean_ss.size:
        cap = _l2_normalize(capsule_vec)
        result["capsule_screenshot_cosine"] = float(np.dot(cap, mean_ss))

    if len(screenshot_vecs) >= 2:
        sim_mat = ss_mat @ ss_mat.T
        n = sim_mat.shape[0]
        triu_idx = np.triu_indices(n, k=1)
        mean_pairwise_sim = float(sim_mat[triu_idx].mean())
        result["screenshot_diversity"] = float(np.clip(1.0 - mean_pairwise_sim, 0.0, 2.0))

    return result
