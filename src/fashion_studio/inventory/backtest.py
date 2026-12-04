"""Profit backtest: what would each ordering policy have earned on the unseen test products?

Policies (all decided BEFORE any sales, one order per product for the 12-week season):
    baseline: order the forecast          order = store-scaled average forecast
    baseline + newsvendor                 order = profit-optimal quantile of the baseline's error distribution
    model: order the forecast             order = LightGBM forecast
    model + newsvendor  (this project)    order = profit-optimal quantile of the model's error distribution
    perfect foresight                     order = actual demand (upper bound, unreachable)

Usage:
    python -m fashion_studio.inventory.backtest --data-root C:\\data\\visuelle2 --embedder clip

Writes results/backtest.md, results/backtest.json and results/inventory_plan_test.csv.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..config import load_config, resolve
from ..forecasting.metrics import interval_coverage
from ..forecasting.models import LGBMRate, StoreScaledMean
from ..forecasting.pipeline import prepare
from .demand import ResidualDemand, oof_totals
from .policy import Economics, build_plan, newsvendor_order


def product_prices(root, products: pd.DataFrame, base_price: float) -> tuple[np.ndarray, str]:
    """Full price per product. VISUELLE 2.0 ships anonymised relative prices; we scale them so the
    median product costs `base_price`. Without a price file every product gets `base_price`."""
    path = root / "price_discount_series.csv"
    if not path.exists() or "external_code" not in products:
        return np.full(len(products), float(base_price)), "flat (no price file)"
    p = pd.read_csv(path, usecols=["external_code", "price"]).groupby("external_code")["price"].median()
    rel = products["external_code"].map(p)
    rel = rel.fillna(rel.median()) / p.median()
    return rel.to_numpy(dtype=float) * base_price, "relative prices from price_discount_series.csv"


def evaluate_policy(order, demand, price, econ: Economics) -> dict[str, float]:
    sold = np.minimum(order, demand)
    return {
        "profit": float(econ.profit(order, demand, price).sum()),
        "units_ordered": float(order.sum()),
        "leftover_%_of_ordered": float((order - sold).sum() / max(order.sum(), 1) * 100),
        "lost_sales_%_of_demand": float((demand - sold).sum() / max(demand.sum(), 1) * 100),
        "fill_rate_%": float(sold.sum() / max(demand.sum(), 1) * 100),
    }


def run(cfg: dict) -> dict:
    icfg, mcfg = cfg["inventory"], cfg["models"]
    seed = cfg["output"]["seed"]
    econ = Economics(icfg["unit_cost_ratio"], icfg["salvage_ratio"], icfg["avg_selling_discount"])
    print(f"Economics: cost {econ.unit_cost_ratio:.0%}, salvage {econ.salvage_ratio:.0%}, "
          f"avg discount {econ.avg_selling_discount:.1%} of full price -> critical ratio {econ.critical_ratio:.3f}")

    P = prepare(cfg)
    Ytr, Yte = P.train.sales, P.test.sales
    demand = Yte.sum(axis=1)
    price, price_src = product_prices(resolve(cfg["data"]["root"]), P.test.df, icfg["base_price"])
    print(f"Prices: {price_src}")

    make_lgbm = lambda: LGBMRate(mcfg["lightgbm"], quantiles=(), seed=seed,
                                 tweedie_variance_power=mcfg.get("tweedie_variance_power", 1.3))
    print("Fitting models + out-of-fold error distributions (5 folds)")
    lgbm = make_lgbm().fit(P.f_train, Ytr)
    base = StoreScaledMean().fit(P.f_train, Ytr)
    fc_model = lgbm.predict(P.f_test)
    fc_base = base.predict(P.f_test).sum(axis=1)
    dist_model = ResidualDemand().fit(oof_totals(make_lgbm, P.f_train, Ytr, seed=seed), Ytr.sum(axis=1))
    dist_base = ResidualDemand().fit(oof_totals(StoreScaledMean, P.f_train, Ytr, seed=seed), Ytr.sum(axis=1))

    tot_model = fc_model.sum(axis=1)
    orders = {
        "baseline: order the forecast": np.round(fc_base),
        "baseline + newsvendor": newsvendor_order(fc_base, dist_base, econ),
        "model: order the forecast": np.round(tot_model),
        "model + newsvendor (this project)": newsvendor_order(tot_model, dist_model, econ),
        "perfect foresight (upper bound)": demand.copy(),
    }
    rows = {name: evaluate_policy(q, demand, price, econ) for name, q in orders.items()}
    best_possible = rows["perfect foresight (upper bound)"]["profit"]
    for r in rows.values():
        r["%_of_max_profit"] = r["profit"] / best_possible * 100
    ours, ref = rows["model + newsvendor (this project)"], rows["baseline: order the forecast"]
    summary = {
        "profit_uplift_vs_baseline_%": (ours["profit"] - ref["profit"]) / abs(ref["profit"]) * 100,
        "profit_uplift_vs_baseline_newsvendor_%":
            (ours["profit"] - rows["baseline + newsvendor"]["profit"]) / abs(rows["baseline + newsvendor"]["profit"]) * 100,
        "calibrated_P10_P90_coverage_%": interval_coverage(
            demand, dist_model.quantile(tot_model, 0.1), dist_model.quantile(tot_model, 0.9)),
        "critical_ratio": econ.critical_ratio,
    }

    # Sensitivity: are the gains robust to the cost / clearance assumptions?
    sens = []
    for cost, salvage in icfg.get("sensitivity", []):
        e = Economics(cost, salvage, econ.avg_selling_discount)
        prof = {
            "base": e.profit(np.round(fc_base), demand, price).sum(),
            "base_nv": e.profit(newsvendor_order(fc_base, dist_base, e), demand, price).sum(),
            "ours": e.profit(newsvendor_order(tot_model, dist_model, e), demand, price).sum(),
            "max": e.profit(demand, demand, price).sum(),
        }
        sens.append({
            "unit_cost_%": cost * 100, "salvage_%": salvage * 100, "critical_ratio": round(e.critical_ratio, 3),
            "uplift_vs_baseline_%": (prof["ours"] - prof["base"]) / abs(prof["base"]) * 100,
            "uplift_vs_baseline_newsvendor_%": (prof["ours"] - prof["base_nv"]) / abs(prof["base_nv"]) * 100,
            "ours_%_of_max": prof["ours"] / prof["max"] * 100,
            "baseline_%_of_max": prof["base"] / prof["max"] * 100,
        })
    sens_table = pd.DataFrame(sens).round(1)
    if len(sens_table):
        sens_table["critical_ratio"] = [s["critical_ratio"] for s in sens]

    out = resolve(cfg["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).T.round(1)
    table["profit"] = table["profit"].map(lambda v: f"{v:,.0f}")
    table["units_ordered"] = table["units_ordered"].map(lambda v: f"{v:,.0f}")
    (out / "backtest.md").write_text(table.to_markdown() + "\n\nSensitivity to cost / clearance assumptions:\n\n"
                                     + (sens_table.to_markdown(index=False) if len(sens_table) else "(none)") + "\n")
    (out / "backtest.json").write_text(json.dumps({"policies": rows, "summary": summary, "sensitivity": sens,
                                                   "economics": econ.__dict__, "prices": price_src}, indent=2))
    cols = [c for c in ["external_code", "category", "color", "fabric", "n_stores"] if c in P.test.df]
    plan = build_plan(P.test.df[cols], fc_model, dist_model, econ, icfg.get("size_curve"),
                      icfg.get("lead_time_weeks", 2), icfg.get("service_level", 0.95))
    plan["actual_demand"] = demand
    plan.to_csv(out / "inventory_plan_test.csv", index=False)

    print("\nBacktest on test products (profit in currency units of base_price):\n")
    print(table.to_markdown())
    print("\nSummary:", json.dumps({k: round(v, 2) for k, v in summary.items()}))
    if len(sens_table):
        print("\nSensitivity to cost / clearance assumptions:\n")
        print(sens_table.to_markdown(index=False))
    print(f"Plan with order quantities and size split: {out / 'inventory_plan_test.csv'}")
    return {"policies": rows, "summary": summary, "sensitivity": sens}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--embedder", default=None, choices=["color_hist", "clip"])
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.embedder:
        cfg["features"]["image_embedder"] = args.embedder
    if args.results_dir:
        cfg["output"]["results_dir"] = args.results_dir
    run(cfg)


if __name__ == "__main__":
    main()
