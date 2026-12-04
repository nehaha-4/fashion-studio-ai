"""Colourways: recolour a garment while keeping its shading, folds and silhouette.

Deterministic (no AI model needed): the garment's light/dark pattern is kept and multiplied
onto the target colour. Fast enough to try every colour in the catalogue in a second.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Approximate RGB for colour names used in VISUELLE 2.0 (unknown names fall back to grey)
COLOR_RGB = {
    "black": (30, 30, 32), "white": (245, 245, 242), "grey": (140, 140, 140), "gray": (140, 140, 140),
    "blue": (40, 75, 165), "light blue": (150, 190, 230), "dark blue": (25, 40, 90), "navy": (25, 35, 80),
    "red": (185, 30, 40), "bordeaux": (100, 20, 35), "pink": (235, 160, 185), "fuchsia": (200, 40, 130),
    "violet": (120, 70, 160), "purple": (110, 50, 140), "green": (45, 120, 70), "light green": (150, 205, 150),
    "olive": (110, 110, 50), "yellow": (235, 205, 60), "orange": (235, 130, 40), "brown": (110, 70, 40),
    "beige": (215, 195, 160), "camel": (190, 150, 100), "cream": (240, 230, 205), "khaki": (170, 160, 110),
    "gold": (210, 175, 70), "silver": (190, 190, 195), "turquoise": (60, 190, 185), "coral": (240, 120, 100),
    "light pink": (245, 200, 210), "light grey": (200, 200, 200), "dark grey": (80, 80, 80),
}


def garment_mask(img: Image.Image, tolerance: float = 40.0) -> np.ndarray:
    """True where the pixel belongs to the garment.

    1. Estimate the background colour from the image border (works for white, grey or any plain colour).
    2. Background = pixels close to that colour AND connected to the image edge. Light areas inside
       a light garment are not connected to the edge, so they stay part of the garment.
    3. Fill holes and keep the largest object (drops specks and shaded corners).
    """
    from scipy import ndimage

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg_like = np.linalg.norm(arr - np.median(border, axis=0), axis=2) <= tolerance
    labels, _ = ndimage.label(bg_like)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    background = np.isin(labels, edge_labels[edge_labels > 0])
    fg = ndimage.binary_opening(~background, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    labels, n = ndimage.label(fg)
    if n == 0:
        return fg
    sizes = ndimage.sum(fg, labels, range(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def recolor(img: Image.Image, color: str | tuple[int, int, int]) -> Image.Image:
    rgb = np.array(COLOR_RGB.get(color, (140, 140, 140)) if isinstance(color, str) else color, dtype=np.float32)
    src = np.asarray(img.convert("RGB"), dtype=np.float32)
    mask = garment_mask(img)
    if not mask.any():
        return img.convert("RGB")
    lum = src.mean(axis=2)
    shade = lum / max(np.median(lum[mask]), 1.0)     # 1.0 = typical brightness of the garment
    shade = np.clip(shade, 0.25, 1.6)[..., None]
    target = np.clip(rgb[None, None, :] * shade, 0, 255)
    out = np.where(mask[..., None], target, src)
    return Image.fromarray(out.astype(np.uint8))
