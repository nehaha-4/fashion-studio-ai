"""Generate a synthetic dataset in the VISUELLE 2.0 file layout.

This lets the whole pipeline run before you download the real dataset.
The files match what the official loader expects:

    <out>/stfore_train.csv, <out>/stfore_test.csv
        columns: external_code, retail, season, category, color, fabric,
                 release_date, image_path, restock, 0..11 (weekly sales)
        (the official code reads the LAST 13 columns as restock + 12 weeks)
    <out>/sales.csv               all rows (default: season split, test = SS19 + AW19)
    <out>/vis2_gtrends_data.csv   weekly Google-Trends-like signal per attribute
    <out>/images/<code>.png       a simple garment silhouette in the product color

Usage:
    python -m fashion_studio.forecasting.sample_data --out data/raw/sample --n-products 1500
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CATEGORIES = {
    # name: (silhouette, base popularity)
    "short sleeves": ("top", 1.3),
    "long sleeve": ("top", 1.1),
    "solid color top": ("top", 1.0),
    "patterned top": ("top", 0.9),
    "sheath dress": ("dress", 1.0),
    "long dress": ("dress", 0.8),
    "trapeze dress": ("dress", 0.9),
    "miniskirt": ("skirt", 0.8),
    "culottes": ("trousers", 0.7),
    "shorts": ("trousers", 0.9),
    "short cardigan": ("outer", 0.7),
    "medium coat": ("outer", 0.6),
}
SUMMER_CATS = {"short sleeves", "shorts", "miniskirt", "trapeze dress", "solid color top"}

COLORS = {
    "black": (25, 25, 25),
    "white": (240, 240, 240),
    "blue": (40, 70, 160),
    "light blue": (150, 190, 230),
    "red": (190, 30, 40),
    "pink": (235, 160, 180),
    "green": (40, 120, 70),
    "yellow": (235, 200, 50),
    "beige": (215, 195, 160),
    "grey": (130, 130, 130),
}
COLOR_POP = {"black": 1.3, "white": 1.2, "blue": 1.0, "light blue": 0.9, "red": 0.8,
             "pink": 0.8, "green": 0.7, "yellow": 0.6, "beige": 1.0, "grey": 0.9}

FABRICS = {"cotton": 1.2, "denim": 1.0, "linen": 0.8, "viscose": 0.9,
           "polyester": 0.8, "wool": 0.7, "crepe": 0.8, "striped jersey": 0.9}
PATTERNED_FABRICS = {"denim", "striped jersey"}


def _mondays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="W-MON")


def make_gtrends(rng: np.random.Generator, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """One seasonal + drifting + noisy series (0-100) per attribute value."""
    t = np.arange(len(weeks))
    cols = {}
    for name in list(CATEGORIES) + list(COLORS) + list(FABRICS):
        summer = name in SUMMER_CATS or name in {"linen", "white", "yellow", "light blue"}
        phase = 0.0 if summer else np.pi
        season = np.sin(2 * np.pi * t / 52.18 - np.pi / 2 + phase)  # peaks mid-year if summer
        drift = np.cumsum(rng.normal(0, 0.06, len(t)))
        series = 50 + 20 * season + 8 * drift + rng.normal(0, 4, len(t))
        cols[name] = np.clip(series, 0, 100)
    return pd.DataFrame(cols, index=weeks).rename_axis("date")


def draw_garment(path: Path, silhouette: str, rgb: tuple[int, int, int], patterned: bool,
                 rng: np.random.Generator) -> None:
    img = Image.new("RGB", (128, 128), (250, 250, 250))
    d = ImageDraw.Draw(img)
    jitter = tuple(int(np.clip(c + rng.normal(0, 12), 0, 255)) for c in rgb)
    if silhouette == "top":
        d.polygon([(34, 30), (94, 30), (114, 52), (98, 60), (94, 104), (34, 104), (30, 60), (14, 52)], fill=jitter)
    elif silhouette == "dress":
        d.polygon([(46, 18), (82, 18), (88, 50), (108, 114), (20, 114), (40, 50)], fill=jitter)
    elif silhouette == "skirt":
        d.polygon([(42, 34), (86, 34), (104, 96), (24, 96)], fill=jitter)
    elif silhouette == "trousers":
        d.polygon([(36, 20), (92, 20), (98, 110), (70, 110), (64, 54), (58, 110), (30, 110)], fill=jitter)
    else:  # outer
        d.polygon([(30, 20), (98, 20), (120, 60), (104, 66), (100, 118), (28, 118), (24, 66), (8, 60)], fill=jitter)
        d.line([(64, 20), (64, 118)], fill=(60, 60, 60), width=2)
    if patterned:
        for y in range(20, 120, 8):
            d.line([(0, y), (128, y)], fill=tuple(max(0, c - 60) for c in jitter), width=2)
        # keep stripes only on the garment: re-mask background
        bg = Image.new("RGB", (128, 128), (250, 250, 250))
        mask = Image.eval(img.convert("L"), lambda v: 0 if v >= 249 else 255)
        img = Image.composite(img, bg, mask)
    img.save(path)


def generate(out: Path, n_products: int = 1500, seed: int = 21) -> None:
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    weeks = _mondays("2015-01-05", "2020-12-28")
    gtrends = make_gtrends(rng, weeks)
    gtrends.to_csv(out / "vis2_gtrends_data.csv")

    release_weeks = _mondays("2017-01-02", "2019-12-30")
    rows = []
    for i in range(n_products):
        code = 10000 + i
        cat = rng.choice(list(CATEGORIES))
        col = rng.choice(list(COLORS))
        fab = rng.choice(list(FABRICS))
        release = release_weeks[rng.integers(len(release_weeks))]
        # Seasons are labelled by the selling year, like VISUELLE (SS = spring/summer, AW = autumn/winter)
        season = ("SS" if 1 <= release.month <= 6 else "AW") + str(release.year)[-2:]
        silhouette, cat_pop = CATEGORIES[cat]

        # Demand drivers: attribute popularity x pre-release trend momentum x season fit
        hist = gtrends.loc[:release - pd.Timedelta(days=1)].iloc[-8:]
        trend_level = (hist[cat].mean() + hist[col].mean() + hist[fab].mean()) / 150.0
        season_fit = 1.25 if (cat in SUMMER_CATS) == season.startswith("SS") else 0.8
        latent = cat_pop * COLOR_POP[col] * FABRICS[fab] * season_fit * trend_level
        total_demand = 60 * latent * rng.lognormal(0, 0.35)

        # Curve shape: fast fashion peaks early then decays
        peak = rng.uniform(0.5, 2.5)
        decay = rng.uniform(0.15, 0.35)
        w = np.arange(12)
        shape = (w + 1) ** peak * np.exp(-decay * (w + 1) * 2.2)
        shape = shape / shape.sum()

        # Wider distribution -> more total sales (but not perfectly proportional), like real retail
        n_stores = int(rng.integers(3, 25))
        total_demand *= (n_stores / 6) ** 0.85
        store_ids = rng.choice(np.arange(1, 60), size=n_stores, replace=False)
        store_share = rng.dirichlet(np.ones(n_stores) * 3)
        img_name = f"{code}.png"
        draw_garment(out / "images" / img_name, silhouette, COLORS[col], fab in PATTERNED_FABRICS, rng)

        for s, share in zip(store_ids, store_share):
            sales = rng.poisson(total_demand * share * shape)
            restock = int(sales.sum() * rng.uniform(1.0, 1.4)) + 1
            rows.append([code, int(s), season, cat, col, fab, release.date().isoformat(),
                         img_name, restock, *sales.tolist()])

    cols = ["external_code", "retail", "season", "category", "color", "fabric",
            "release_date", "image_path", "restock"] + [str(i) for i in range(12)]
    df = pd.DataFrame(rows, columns=cols)

    # sales.csv: every product-store row (used by the default season split)
    df.to_csv(out / "sales.csv")

    # stfore_* files: temporal split: last ~20% of release dates are the test set (new products the model never saw)
    cutoff = pd.Timestamp("2019-06-03")
    rd = pd.to_datetime(df["release_date"])
    df[rd < cutoff].to_csv(out / "stfore_train.csv", index=False)
    df[rd >= cutoff].to_csv(out / "stfore_test.csv", index=False)
    print(f"Wrote {df.external_code.nunique()} products / {len(df)} product-store rows to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/sample")
    ap.add_argument("--n-products", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()
    generate(Path(args.out), args.n_products, args.seed)


if __name__ == "__main__":
    main()
