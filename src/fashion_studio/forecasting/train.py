"""Train and evaluate all Phase 1 forecasting models.

Usage:
    python -m fashion_studio.forecasting.train                       # uses configs/config.yaml
    python -m fashion_studio.forecasting.train --data-root data/raw/visuelle2 --embedder clip

Outputs (in results/):
    metrics.json            metrics per model
    metrics.md              same as a markdown table (paste into README)
    test_predictions.csv    per-product totals: actual, each model, P10/P50/P90
    feature_importance.csv  LightGBM feature importance
    forecaster.joblib       fitted feature builder + models (used by the studio / API later)
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from ..config import load_config, resolve
from .data import load_gtrends, load_season_split, load_split
from .features import FeatureBuilder, get_embedder
from .metrics import evaluate, interval_coverage, pinball_loss
from .models import AttributeMean, GlobalMean, HybridTotalShape, KNNAnalog, LGBMRate, StoreScaledMean


def run(cfg: dict) -> dict:
    t0 = time.time()
    dcfg, mcfg = cfg["data"], cfg["models"]
    root = resolve(dcfg["root"])
    seed = cfg["output"]["seed"]
    np.random.seed(seed)

    print(f"Loading data from {root}")
    if dcfg.get("split", "season") == "season":
        train, test = load_season_split(root, dcfg["sales_file"], dcfg["test_seasons"], dcfg["horizon"])
        print(f"  split: season (test seasons = {', '.join(dcfg['test_seasons'])})")
    else:
        train = load_split(root, dcfg["train_file"], dcfg["horizon"])
        test = load_split(root, dcfg["test_file"], dcfg["horizon"])
        print("  split: files")
    gtrends = load_gtrends(root, dcfg["gtrends_file"])
    print(f"  train products: {len(train)}   test products: {len(test)}")

    embedder = get_embedder(cfg["features"]["image_embedder"])
    fb = FeatureBuilder(gtrends, root / dcfg["images_dir"], embedder,
                        resolve(cfg["features"]["cache_dir"]), dcfg["gtrend_window"], seed=seed,
                        use_store_count=cfg["features"].get("use_store_count", False))
    print(f"Building features (image embedder: {embedder.name}, "
          f"store count as feature: {'on' if fb.use_store_count else 'off'})")
    f_tr = fb.fit_transform(train.df)
    f_te = fb.transform(test.df)
    Ytr, Yte = train.sales, test.sales

    print("Training models")
    preds: dict[str, np.ndarray] = {}
    preds["global_mean"] = GlobalMean().fit(f_tr, Ytr).predict(f_te)
    preds["store_scaled_mean"] = StoreScaledMean().fit(f_tr, Ytr).predict(f_te)
    preds["category_mean"] = AttributeMean("category").fit_df(train.df, Ytr).predict_df(test.df)

    knn = KNNAnalog(k=mcfg["knn"]["k"]).fit(f_tr, Ytr)
    preds["knn_analog"] = knn.predict(f_te)

    lgbm = LGBMRate(mcfg["lightgbm"], mcfg["quantiles"], seed,
                    mcfg.get("tweedie_variance_power", 1.3)).fit(f_tr, Ytr)
    preds["lightgbm"] = lgbm.predict(f_te)

    hybrid = HybridTotalShape(lgbm, knn)
    preds["hybrid_lgbm_knn"] = hybrid.predict(f_te)

    metrics = {name: evaluate(Yte, p) for name, p in preds.items()}

    # Uncertainty for inventory planning
    q = lgbm.predict_total_quantiles(f_te)
    qs = sorted(q)
    true_total = Yte.sum(axis=1)
    lo, hi = q[qs[0]], q[qs[-1]]
    uncertainty = {
        f"coverage_P{int(qs[0]*100)}_P{int(qs[-1]*100)}_%": interval_coverage(true_total, lo, hi),
        **{f"pinball_P{int(k*100)}": pinball_loss(true_total, v, k) for k, v in q.items()},
    }

    # ---- save outputs
    out = resolve(cfg["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best = min(metrics, key=lambda m: metrics[m]["WAPE_weekly"])
    report = {"metrics": metrics, "best_model": best, "uncertainty": uncertainty,
              "n_train": len(train), "n_test": len(test), "embedder": embedder.name,
              "data_root": str(root), "runtime_s": round(time.time() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    table = pd.DataFrame(metrics).T.round(2).sort_values("WAPE_weekly")
    (out / "metrics.md").write_text(table.to_markdown() + "\n")

    pred_df = test.df[["external_code" if "external_code" in test.df else "image_path",
                       "category", "color", "fabric", "release_date"]].copy()
    pred_df["actual_total"] = true_total
    for name, p in preds.items():
        pred_df[f"pred_{name}"] = p.sum(axis=1).round(1)
    for k, v in q.items():
        pred_df[f"P{int(k*100)}_total"] = v.round(1)
    pred_df.to_csv(out / "test_predictions.csv", index=False)

    lgbm.feature_importance(fb.feature_names).to_csv(out / "feature_importance.csv", header=["gain"])
    fb_save = fb.embedder  # embedders with torch models are not pickled; rebuild by name on load
    fb.embedder = None
    joblib.dump({"feature_builder": fb, "embedder_name": fb_save.name, "knn": knn, "lgbm": lgbm,
                 "best_model": best}, out / "forecaster.joblib")
    fb.embedder = fb_save

    print("\nTest-set results (lower is better):\n")
    print(table.to_markdown())
    print("\nUncertainty (12-week total):", json.dumps({k: round(v, 2) for k, v in uncertainty.items()}))
    print(f"\nBest model: {best}.  Outputs written to {out}  ({report['runtime_s']}s)")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None, help="override data.root")
    ap.add_argument("--embedder", default=None, choices=["color_hist", "clip"])
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--split", default=None, choices=["season", "files"])
    ap.add_argument("--store-count-feature", action="store_true",
                    help="also give the launch store count to LightGBM as an input feature")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.embedder:
        cfg["features"]["image_embedder"] = args.embedder
    if args.store_count_feature:
        cfg["features"]["use_store_count"] = True
    if args.split:
        cfg["data"]["split"] = args.split
    if args.results_dir:
        cfg["output"]["results_dir"] = args.results_dir
    run(cfg)


if __name__ == "__main__":
    main()
