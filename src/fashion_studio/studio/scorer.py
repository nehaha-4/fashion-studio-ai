"""Design scorer: picture of a new design -> demand forecast -> order plan.

Build once (trains on ALL products, since this is the production model, not an evaluation):
    python -m fashion_studio.studio.scorer --data-root C:\\data\\visuelle2 --embedder clip

Then score any image of a design from Python or the studio app:
    scorer = DesignScorer.load()
    scorer.score("my_design.png", category="long dress", color="red", fabric="cotton",
                 release_date="2020-03-02", n_stores=20)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import load_config, resolve
from ..forecasting.data import ATTRS, ProductData
from ..forecasting.features import FeatureBuilder, get_embedder
from ..forecasting.models import LGBMRate
from ..forecasting.pipeline import load_data
from ..forecasting.data import load_gtrends
from ..inventory.demand import ResidualDemand, oof_totals
from ..inventory.policy import Economics, newsvendor_order, reorder_week, size_split

DEFAULT_PATH = "results/design_scorer.joblib"


def _concat(a: ProductData, b: ProductData) -> ProductData:
    return ProductData(df=pd.concat([a.df, b.df], ignore_index=True), sales=np.vstack([a.sales, b.sales]))


@dataclass
class DesignScore:
    category: str
    color: str
    fabric: str
    weekly_forecast: np.ndarray      # 12 weeks, units
    p10: float
    mean: float
    p90: float
    order_qty: int
    sizes: dict
    reorder_week: int | None
    expected_profit: float

    def as_row(self) -> dict:
        return {"category": self.category, "color": self.color, "fabric": self.fabric,
                "demand_P10": round(self.p10), "demand_mean": round(self.mean), "demand_P90": round(self.p90),
                "order_qty": self.order_qty, **{f"size_{k}": v for k, v in self.sizes.items()},
                "reorder_week": self.reorder_week, "expected_profit": round(self.expected_profit)}


class DesignScorer:
    def __init__(self, builder: FeatureBuilder, embedder_name: str, model: LGBMRate, dist: ResidualDemand,
                 econ: Economics, vocab: dict[str, list[str]], defaults: dict, inventory_cfg: dict):
        self.builder = builder
        self.embedder_name = embedder_name
        self.model = model
        self.dist = dist
        self.econ = econ
        self.vocab = vocab
        self.defaults = defaults
        self.icfg = inventory_cfg

    # ------------------------------------------------------------------ build / save / load
    @classmethod
    def build(cls, cfg: dict, verbose: bool = True) -> "DesignScorer":
        dcfg, mcfg, icfg = cfg["data"], cfg["models"], cfg["inventory"]
        root, seed = resolve(dcfg["root"]), cfg["output"]["seed"]
        train, test = load_data(cfg)
        data = _concat(train, test)
        if verbose:
            print(f"Building design scorer on all {len(data)} products ({cfg['features']['image_embedder']} features)")
        fb = FeatureBuilder(load_gtrends(root, dcfg["gtrends_file"]), root / dcfg["images_dir"],
                            get_embedder(cfg["features"]["image_embedder"]), resolve(cfg["features"]["cache_dir"]),
                            dcfg["gtrend_window"], seed=seed,
                            use_store_count=cfg["features"].get("use_store_count", False))
        feats = fb.fit_transform(data.df)
        make = lambda: LGBMRate(mcfg["lightgbm"], quantiles=(), seed=seed,
                                tweedie_variance_power=mcfg.get("tweedie_variance_power", 1.3))
        model = make().fit(feats, data.sales)
        if verbose:
            print("Calibrating demand ranges (5-fold out-of-fold errors)")
        dist = ResidualDemand().fit(oof_totals(make, feats, data.sales, seed=seed), data.sales.sum(axis=1))
        econ = Economics(icfg["unit_cost_ratio"], icfg["salvage_ratio"], icfg["avg_selling_discount"])
        vocab = {a: sorted(data.df[a].astype(str).unique().tolist()) for a in ATTRS}
        defaults = {"n_stores": int(data.df["n_stores"].median()),
                    "release_date": str(data.df["release_date"].max().date())}
        fb.embedder = None          # torch models are not pickled; rebuilt by name on load
        fb.cache_dir = None         # never cache embeddings of new designs
        return cls(fb, cfg["features"]["image_embedder"], model, dist, econ, vocab, defaults, icfg)

    def save(self, path: str | Path = DEFAULT_PATH) -> Path:
        path = resolve(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        emb, self.builder.embedder = self.builder.embedder, None
        joblib.dump(self, path)
        self.builder.embedder = emb
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH, device: str | None = "cpu") -> "DesignScorer":
        """Load a saved scorer. CLIP runs on CPU by default so the GPU stays free for image generation."""
        scorer: DesignScorer = joblib.load(resolve(path))
        scorer.builder.embedder = get_embedder(scorer.embedder_name, device=device)
        return scorer

    # ------------------------------------------------------------------ scoring
    def score_many(self, image_paths: list[str | Path], attrs: list[dict], release_date: str | None = None,
                   n_stores: int | None = None, price: float | None = None) -> list[DesignScore]:
        release = pd.Timestamp(release_date or self.defaults["release_date"])
        n_stores = int(n_stores or self.defaults["n_stores"])
        price = float(price or self.icfg.get("base_price", 1000))
        df = pd.DataFrame([{
            "category": a["category"], "color": a["color"], "fabric": a["fabric"],
            "release_date": release, "image_path": str(Path(p).resolve()), "n_stores": n_stores,
        } for p, a in zip(image_paths, attrs)])
        feats = self.builder.transform(df)
        weekly = self.model.predict(feats)
        total = weekly.sum(axis=1)
        order = newsvendor_order(total, self.dist, self.econ)
        scenarios = self.dist.samples(total)                      # demand scenarios per design
        exp_profit = np.array([self.econ.profit(np.full(scenarios.shape[1], q), scenarios[i], np.full(scenarios.shape[1], price)).mean()
                               for i, q in enumerate(order)])
        out = []
        for i, a in enumerate(attrs):
            q = int(order[i])
            out.append(DesignScore(
                category=a["category"], color=a["color"], fabric=a["fabric"], weekly_forecast=weekly[i],
                p10=float(self.dist.quantile(total[i:i + 1], 0.1)[0]), mean=float(total[i]),
                p90=float(self.dist.quantile(total[i:i + 1], 0.9)[0]), order_qty=q,
                sizes=size_split(q, self.icfg.get("size_curve")),
                reorder_week=reorder_week(weekly[i], q, self.icfg.get("lead_time_weeks", 2),
                                          self.icfg.get("service_level", 0.95)),
                expected_profit=float(exp_profit[i]),
            ))
        return out

    def score(self, image_path, category: str, color: str, fabric: str, **kw) -> DesignScore:
        return self.score_many([image_path], [{"category": category, "color": color, "fabric": fabric}], **kw)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--embedder", default=None, choices=["color_hist", "clip"])
    ap.add_argument("--out", default=DEFAULT_PATH)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.embedder:
        cfg["features"]["image_embedder"] = args.embedder
    # Import the class by its real module name: when this file runs as `python -m ...` the local
    # class is "__main__.DesignScorer", which other programs could not unpickle.
    from fashion_studio.studio.scorer import DesignScorer as Scorer

    path = Scorer.build(cfg).save(args.out)
    print(f"Saved design scorer to {path}")


if __name__ == "__main__":
    main()
