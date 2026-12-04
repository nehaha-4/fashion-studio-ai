"""Shared helper: load the configured split and build features (used by train, ablation, backtest)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import resolve
from .data import ProductData, load_gtrends, load_season_split, load_split
from .features import FeatureBuilder, get_embedder


@dataclass
class Prepared:
    train: ProductData
    test: ProductData
    f_train: dict[str, np.ndarray]
    f_test: dict[str, np.ndarray]
    builder: FeatureBuilder


def load_data(cfg: dict) -> tuple[ProductData, ProductData]:
    dcfg = cfg["data"]
    root = resolve(dcfg["root"])
    if dcfg.get("split", "season") == "season":
        return load_season_split(root, dcfg["sales_file"], dcfg["test_seasons"], dcfg["horizon"])
    return (load_split(root, dcfg["train_file"], dcfg["horizon"]),
            load_split(root, dcfg["test_file"], dcfg["horizon"]))


def prepare(cfg: dict, verbose: bool = True) -> Prepared:
    dcfg = cfg["data"]
    root = resolve(dcfg["root"])
    train, test = load_data(cfg)
    if verbose:
        print(f"Loading data from {root}\n  train products: {len(train)}   test products: {len(test)}")
    gtrends = load_gtrends(root, dcfg["gtrends_file"])
    embedder = get_embedder(cfg["features"]["image_embedder"])
    fb = FeatureBuilder(gtrends, root / dcfg["images_dir"], embedder,
                        resolve(cfg["features"]["cache_dir"]), dcfg["gtrend_window"],
                        seed=cfg["output"]["seed"],
                        use_store_count=cfg["features"].get("use_store_count", False))
    if verbose:
        print(f"Building features (image embedder: {embedder.name})")
    return Prepared(train, test, fb.fit_transform(train.df), fb.transform(test.df), fb)
