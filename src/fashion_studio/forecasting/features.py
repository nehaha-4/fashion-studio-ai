"""Feature building: attributes, Google Trends, calendar, and image embeddings.

Everything here uses only information available BEFORE the product's release date,
so the model can be applied to a brand-new design from the studio.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder

from .data import ATTRS

ImageFile.LOAD_TRUNCATED_IMAGES = True  # accept slightly truncated JPEGs instead of crashing


# --------------------------------------------------------------------------- images

BAD_IMAGES: list[str] = []


def load_image(path: Path) -> Image.Image:
    """Open an image as RGB. Unreadable or missing files become a blank white image
    (so one bad file doesn't stop training) and are recorded in BAD_IMAGES."""
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except (OSError, ValueError, SyntaxError):
        BAD_IMAGES.append(str(path))
        return Image.new("RGB", (224, 224), (255, 255, 255))

class ColorHistEmbedder:
    """Lightweight embedding: HSV colour histogram + shape statistics. No GPU needed."""

    name = "color_hist"

    def embed(self, paths: list[Path]) -> np.ndarray:
        out = []
        for p in paths:
            img = load_image(p).resize((96, 96))
            hsv = np.asarray(img.convert("HSV"), dtype=float) / 255.0
            rgb = np.asarray(img, dtype=float) / 255.0
            fg = rgb.mean(axis=2) < 0.96                    # garment pixels (background is near-white)
            px = hsv[fg] if fg.any() else hsv.reshape(-1, 3)
            hist, _ = np.histogramdd(px, bins=(8, 3, 3), range=((0, 1), (0, 1), (0, 1)))
            hist = hist.ravel() / max(len(px), 1)
            gray = rgb.mean(axis=2)
            edges = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()
            rows = fg.any(axis=1)
            cols = fg.any(axis=0)
            h = rows.sum() / fg.shape[0]
            w = cols.sum() / fg.shape[1]
            shape = [fg.mean(), h, w, h / max(w, 1e-6), edges]
            mean_rgb = rgb[fg].mean(axis=0) if fg.any() else rgb.reshape(-1, 3).mean(axis=0)
            out.append(np.concatenate([hist, mean_rgb, shape]))
        return np.vstack(out).astype(np.float32)


class ClipEmbedder:
    """CLIP ViT-B-32 image embeddings (pip install -r requirements-clip.txt)."""

    name = "clip"

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k",
                 device: str | None = None):
        import open_clip  # imported lazily so the base install stays light
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """Normalised CLIP text embeddings (used for zero-shot attribute tagging)."""
        with self.torch.no_grad():
            f = self.model.encode_text(self.tokenizer(texts).to(self.device))
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)

    def embed(self, paths: list[Path], batch_size: int = 64) -> np.ndarray:
        import time

        feats, t0 = [], time.time()
        with self.torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = self.torch.stack([self.preprocess(load_image(p)) for p in paths[i:i + batch_size]])
                f = self.model.encode_image(batch.to(self.device))
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu().numpy())
                done = min(i + batch_size, len(paths))
                rate = done / max(time.time() - t0, 1e-6)
                eta = (len(paths) - done) / rate
                print(f"\r  CLIP: {done}/{len(paths)} images  (~{eta / 60:.1f} min left)", end="", flush=True)
        print()
        return np.vstack(feats).astype(np.float32)


def get_embedder(name: str, device: str | None = None):
    if name == "color_hist":
        return ColorHistEmbedder()
    if name == "clip":
        return ClipEmbedder(device=device)
    raise ValueError(f"Unknown image_embedder: {name}")


def embed_images(df: pd.DataFrame, images_dir: Path, embedder, cache_dir: Path | None) -> np.ndarray:
    """Embed every product image, caching results on disk."""
    paths = [images_dir / p for p in df["image_path"]]
    if cache_dir is None:
        return embedder.embed(paths)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("|".join(map(str, paths)) + embedder.name).encode()).hexdigest()[:16]
    cache = cache_dir / f"emb_{embedder.name}_{key}.npy"
    if cache.exists():
        return np.load(cache)
    n_bad = len(BAD_IMAGES)
    emb = embedder.embed(paths)
    bad = BAD_IMAGES[n_bad:]
    if bad:
        print(f"  WARNING: {len(bad)} unreadable image(s) replaced with a blank image, e.g.:")
        for b in bad[:5]:
            print(f"    {b}")
    np.save(cache, emb)
    return emb


# --------------------------------------------------------------------------- trends

def gtrend_windows(df: pd.DataFrame, gtrends: pd.DataFrame, window: int = 52) -> np.ndarray:
    """For each product, the `window` weeks of trends before release for category/color/fabric.

    Returns array (n_products, 3, window). Missing attributes / history are zero-padded.
    """
    out = np.zeros((len(df), len(ATTRS), window), dtype=np.float32)
    for i, row in enumerate(df.itertuples(index=False)):
        hist = gtrends.loc[: row.release_date - pd.Timedelta(days=1)]
        for j, attr in enumerate(ATTRS):
            val = getattr(row, attr)
            if val in hist.columns:
                s = hist[val].to_numpy()[-window:]
                out[i, j, window - len(s):] = s
    return out


def gtrend_summary(windows: np.ndarray) -> np.ndarray:
    """Turn raw windows into a handful of interpretable features per attribute."""
    feats = []
    t = np.arange(windows.shape[-1])
    for j in range(windows.shape[1]):
        w = windows[:, j, :]
        last4 = w[:, -4:].mean(axis=1)
        last12 = w[:, -12:].mean(axis=1)
        mean52 = w.mean(axis=1)
        slope12 = np.polyfit(t[-12:], w[:, -12:].T, 1)[0]
        momentum = last4 / (mean52 + 1e-6)
        feats += [last4, last12, mean52, slope12, momentum]
    return np.column_stack(feats).astype(np.float32)


def calendar_features(df: pd.DataFrame) -> np.ndarray:
    rd = df["release_date"]
    woy = rd.dt.isocalendar().week.to_numpy(dtype=float)
    month = rd.dt.month.to_numpy(dtype=float)
    return np.column_stack([
        np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
    ]).astype(np.float32)


# --------------------------------------------------------------------------- builder

class FeatureBuilder:
    """Fit on the training set, then transform train/test/new designs the same way."""

    def __init__(self, gtrends: pd.DataFrame, images_dir: Path, embedder, cache_dir: Path | None,
                 gtrend_window: int = 52, n_pca: int = 16, seed: int = 21,
                 use_store_count: bool = False):
        self.gtrends = gtrends
        self.images_dir = Path(images_dir)
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.window = gtrend_window
        self.n_pca = n_pca
        self.seed = seed
        # The number of launch stores is always passed to models as feats["n_stores"] (they
        # predict per-store sales and multiply). This flag additionally adds it as an input feature.
        self.use_store_count = use_store_count
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.pca: PCA | None = None
        self.feature_names: list[str] = []

    def _parts(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        emb = embed_images(df, self.images_dir, self.embedder, self.cache_dir)
        windows = gtrend_windows(df, self.gtrends, self.window)
        if self.use_store_count and "n_stores" in df:
            stores = np.log1p(df[["n_stores"]].to_numpy(dtype=np.float32))
        else:
            stores = np.zeros((len(df), 0), dtype=np.float32)
        n_stores = (df["n_stores"].to_numpy(dtype=float) if "n_stores" in df
                    else np.ones(len(df)))
        return {"emb": emb, "gt_windows": windows, "gt": gtrend_summary(windows),
                "cal": calendar_features(df), "stores": stores, "n_stores": np.maximum(n_stores, 1)}

    def fit_transform(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        parts = self._parts(df)
        attrs = self.ohe.fit_transform(df[ATTRS].astype(str))
        n_comp = min(self.n_pca, parts["emb"].shape[1], len(df) - 1)
        self.pca = PCA(n_components=n_comp, random_state=self.seed).fit(parts["emb"])
        self.feature_names = (
            list(self.ohe.get_feature_names_out(ATTRS))
            + [f"gt_{a}_{s}" for a in ATTRS for s in ["last4", "last12", "mean52", "slope12", "momentum"]]
            + ["woy_sin", "woy_cos", "month_sin", "month_cos"]
            + (["log_n_stores"] if parts["stores"].shape[1] else [])
            + [f"img_pc{i}" for i in range(n_comp)]
        )
        return self._assemble(parts, attrs)

    def transform(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        parts = self._parts(df)
        attrs = self.ohe.transform(df[ATTRS].astype(str))
        return self._assemble(parts, attrs)

    def _assemble(self, parts: dict[str, np.ndarray], attrs: np.ndarray) -> dict[str, np.ndarray]:
        img_pcs = self.pca.transform(parts["emb"])
        tab = np.hstack([attrs, parts["gt"], parts["cal"], parts["stores"], img_pcs]).astype(np.float32)
        return {**parts, "attrs": attrs.astype(np.float32), "tab": tab}
