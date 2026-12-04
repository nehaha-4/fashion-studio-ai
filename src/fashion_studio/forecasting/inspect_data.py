"""Print a quick report on a VISUELLE-style dataset folder, to check layout, scaling and splits.

Usage:
    python -m fashion_studio.forecasting.inspect_data --data-root C:\\data\\visuelle2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def describe(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name}: {df.shape[0]} rows x {df.shape[1]} cols")
    print("columns:", list(df.columns))
    print(df.head(3).to_string())
    last13 = df.iloc[:, -13:]
    print("\nlast 13 columns (expected: restock + 12 weekly sales):", list(last13.columns))
    print(last13.describe().T[["mean", "min", "max"]].round(3).to_string())
    sales = df.iloc[:, -12:].to_numpy(dtype=float)
    print(f"sales: share of zeros={np.mean(sales == 0):.2%}, "
          f"integer-valued={np.allclose(sales, np.round(sales))}, max={sales.max():.3f}")
    if "release_date" in df:
        rd = pd.to_datetime(df["release_date"])
        print(f"release_date: {rd.min().date()} -> {rd.max().date()}")
    for c in ["external_code", "retail", "season"]:
        if c in df:
            print(f"{c}: {df[c].nunique()} unique", (sorted(df[c].unique())[:10] if c == "season" else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    root = Path(ap.parse_args().data_root)

    print("Files in", root)
    for p in sorted(root.iterdir()):
        size = f"{p.stat().st_size / 1e6:.1f} MB" if p.is_file() else "<dir>"
        print(f"  {p.name:40s} {size}")

    tr = pd.read_csv(root / "stfore_train.csv")
    te = pd.read_csv(root / "stfore_test.csv")
    describe("stfore_train.csv", tr)
    describe("stfore_test.csv", te)

    key = "external_code" if "external_code" in tr else "image_path"
    a, b = set(tr[key]), set(te[key])
    print(f"\n=== Split check on '{key}'")
    print(f"train products={len(a)}  test products={len(b)}  in BOTH={len(a & b)}  test-only={len(b - a)}")

    gt = root / "vis2_gtrends_data.csv"
    if gt.exists():
        g = pd.read_csv(gt, index_col=0)
        print(f"\n=== gtrends: {g.shape}, index {g.index.min()} -> {g.index.max()}")
        print("first columns:", list(g.columns[:12]))


if __name__ == "__main__":
    main()
