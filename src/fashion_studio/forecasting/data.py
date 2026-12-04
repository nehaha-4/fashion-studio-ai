"""Load VISUELLE 2.0 style data and aggregate it to one row per product.

The raw files have one row per (product, store). For new-product forecasting we
predict total demand for a product across all stores, so we sum the store rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ATTRS = ["category", "color", "fabric"]


@dataclass
class ProductData:
    """Product-level table plus the 12-week sales matrix."""

    df: pd.DataFrame          # one row per product: attributes, release_date, image_path, ...
    sales: np.ndarray         # shape (n_products, horizon)

    def __len__(self) -> int:
        return len(self.df)


def _sales_columns(df: pd.DataFrame, horizon: int) -> list[str]:
    """The official loader treats the last `horizon` columns as weekly sales."""
    return list(df.columns[-horizon:])


def _read_raw(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["release_date"])
    if raw.columns[0].startswith("Unnamed"):  # sales.csv has a saved pandas index as first column
        raw = raw.drop(columns=raw.columns[0])
    return raw


def load_split(root: str | Path, filename: str, horizon: int = 12) -> ProductData:
    return aggregate_products(_read_raw(Path(root) / filename), horizon)


def load_season_split(root: str | Path, filename: str, test_seasons: list[str],
                      horizon: int = 12) -> tuple[ProductData, ProductData]:
    """New-product split: every product from `test_seasons` is held out completely.

    This is the right setup for cold-start forecasting: the model never sees any sales of a
    test product, from any store. (The stfore_* files in VISUELLE 2.0 are built for a
    different task and share products between train and test, with sales divided by 53.)
    """
    raw = _read_raw(Path(root) / filename)
    is_test = raw["season"].isin(test_seasons)
    if not is_test.any():
        raise ValueError(f"No rows with season in {test_seasons}; seasons present: {sorted(raw['season'].unique())}")
    return aggregate_products(raw[~is_test], horizon), aggregate_products(raw[is_test], horizon)


def aggregate_products(raw: pd.DataFrame, horizon: int = 12) -> ProductData:
    sales_cols = _sales_columns(raw, horizon)
    restock_col = raw.columns[-(horizon + 1)]
    # Real sales data contains returns as negative values (~0.3% of rows in VISUELLE 2.0).
    # We forecast demand (units sold), so returns are counted as 0.
    raw = raw.copy()
    raw[sales_cols] = raw[sales_cols].clip(lower=0)

    key = "external_code" if "external_code" in raw.columns else "image_path"
    agg = {c: "sum" for c in sales_cols}
    agg[restock_col] = "sum"
    for c in ["season", *ATTRS, "release_date", "image_path"]:
        if c in raw.columns and c != key:
            agg[c] = "first"
    if "retail" in raw.columns:
        agg["retail"] = "nunique"

    prod = raw.groupby(key, sort=False).agg(agg).reset_index()
    prod = prod.rename(columns={restock_col: "restock_total", "retail": "n_stores"})
    sales = prod[sales_cols].to_numpy(dtype=float)
    prod = prod.drop(columns=sales_cols)
    prod.attrs["sales_columns"] = sales_cols
    return ProductData(df=prod.reset_index(drop=True), sales=sales)


def load_gtrends(root: str | Path, filename: str) -> pd.DataFrame:
    gt = pd.read_csv(Path(root) / filename, index_col=0, parse_dates=True)
    return gt.sort_index()
