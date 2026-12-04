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


def load_split(root: str | Path, filename: str, horizon: int = 12) -> ProductData:
    root = Path(root)
    raw = pd.read_csv(root / filename, parse_dates=["release_date"])
    sales_cols = _sales_columns(raw, horizon)
    restock_col = raw.columns[-(horizon + 1)]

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
