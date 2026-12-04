"""Feature ablation: retrain LightGBM with one feature group removed at a time.

Shows which inputs actually help. Writes results/ablation.md and results/ablation.json.

Usage:
    python -m fashion_studio.forecasting.ablation --data-root C:\\data\\visuelle2
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..config import load_config, resolve
from .data import load_gtrends, load_season_split, load_split
from .features import FeatureBuilder, get_embedder
from .metrics import evaluate
from .models import LGBMRate, StoreScaledMean

GROUPS = {
    "images": lambda n: n.startswith("img_"),
    "google_trends": lambda n: n.startswith("gt_"),
    "calendar": lambda n: n.split("_")[0] in ("woy", "month"),
    "attributes": lambda n: n.split("_")[0] in ("category", "color", "fabric"),
}


def run(cfg: dict) -> pd.DataFrame:
    dcfg, mcfg = cfg["data"], cfg["models"]
    root = resolve(dcfg["root"])
    seed = cfg["output"]["seed"]
    if dcfg.get("split", "season") == "season":
        train, test = load_season_split(root, dcfg["sales_file"], dcfg["test_seasons"], dcfg["horizon"])
    else:
        train = load_split(root, dcfg["train_file"], dcfg["horizon"])
        test = load_split(root, dcfg["test_file"], dcfg["horizon"])
    gtrends = load_gtrends(root, dcfg["gtrends_file"])
    fb = FeatureBuilder(gtrends, root / dcfg["images_dir"], get_embedder(cfg["features"]["image_embedder"]),
                        resolve(cfg["features"]["cache_dir"]), dcfg["gtrend_window"], seed=seed,
                        use_store_count=cfg["features"].get("use_store_count", False))
    f_tr, f_te = fb.fit_transform(train.df), fb.transform(test.df)
    names = fb.feature_names

    def fit_eval(keep: list[int]) -> dict:
        sub = lambda f: {**f, "tab": f["tab"][:, keep]}
        model = LGBMRate(mcfg["lightgbm"], mcfg["quantiles"], seed, mcfg.get("tweedie_variance_power", 1.3))
        return evaluate(test.sales, model.fit(sub(f_tr), train.sales).predict(sub(f_te)))

    rows = {"store_scaled_mean (baseline)": evaluate(test.sales, StoreScaledMean().fit(f_tr, train.sales).predict(f_te))}
    all_idx = list(range(len(names)))
    print("Training: all features")
    rows["lightgbm: all features"] = fit_eval(all_idx)
    for group, is_member in GROUPS.items():
        keep = [i for i, n in enumerate(names) if not is_member(n)]
        if len(keep) == len(names):
            continue
        print(f"Training: without {group}")
        rows[f"  without {group}"] = fit_eval(keep)

    table = pd.DataFrame(rows).T.round(2)
    out = resolve(cfg["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.md").write_text(table.to_markdown() + "\n")
    (out / "ablation.json").write_text(json.dumps(rows, indent=2))
    print("\nAblation (lower is better; a group helps if removing it makes WAPE worse):\n")
    print(table.to_markdown())
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--embedder", default=None, choices=["color_hist", "clip"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.embedder:
        cfg["features"]["image_embedder"] = args.embedder
    run(cfg)


if __name__ == "__main__":
    main()
