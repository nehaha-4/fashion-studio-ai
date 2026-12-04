import numpy as np
import pytest

from fashion_studio.inventory.demand import ResidualDemand
from fashion_studio.inventory.policy import Economics, newsvendor_order, reorder_week, size_split


def test_critical_ratio_and_profit():
    e = Economics(unit_cost_ratio=0.4, salvage_ratio=0.2, avg_selling_discount=0.0)
    assert np.isclose(e.critical_ratio, 0.6 / 0.8)
    # order 10, demand 6, price 100: 6*100 + 4*20 - 10*40 = 280
    assert np.isclose(e.profit(np.array([10]), np.array([6]), np.array([100.0]))[0], 280)


def test_economics_rejects_impossible_values():
    with pytest.raises(ValueError):
        Economics(unit_cost_ratio=0.3, salvage_ratio=0.5)


def test_residual_demand_quantiles_are_calibrated():
    rng = np.random.default_rng(0)
    forecast = rng.uniform(20, 200, 4000)
    actual = (forecast + 1) * np.exp(rng.normal(0, 0.5, 4000)) - 1
    d = ResidualDemand().fit(forecast[:2000], actual[:2000])
    lo, hi = d.quantile(forecast[2000:], 0.1), d.quantile(forecast[2000:], 0.9)
    cover = np.mean((actual[2000:] >= lo) & (actual[2000:] <= hi))
    assert 0.75 < cover < 0.85
    assert np.all(d.quantile(forecast, 0.9) >= d.quantile(forecast, 0.5))


def test_newsvendor_orders_more_when_leftovers_are_cheap():
    d = ResidualDemand().fit(np.full(500, 100.0), np.random.default_rng(1).poisson(100, 500))
    cheap_overstock = Economics(unit_cost_ratio=0.3, salvage_ratio=0.25)
    costly_overstock = Economics(unit_cost_ratio=0.6, salvage_ratio=0.0)
    f = np.array([100.0])
    assert newsvendor_order(f, d, cheap_overstock)[0] > newsvendor_order(f, d, costly_overstock)[0]


def test_size_split_sums_exactly():
    for total in [0, 1, 7, 99, 1234]:
        s = size_split(total)
        assert sum(s.values()) == total
        assert all(v >= 0 for v in s.values())
    assert size_split(100, {"S": 1, "M": 1})["S"] == 50


def test_reorder_week():
    weekly = np.full(12, 10.0)
    assert reorder_week(weekly, initial_stock=1000) is None
    w = reorder_week(weekly, initial_stock=60, lead_time=2, service_level=0.95)
    assert w is not None and 0 < w < 6


def test_backtest_runs_on_sample(tmp_path):
    from fashion_studio.config import load_config
    from fashion_studio.forecasting.sample_data import generate
    from fashion_studio.inventory.backtest import run

    generate(tmp_path / "data", n_products=300, seed=5)
    cfg = load_config()
    cfg["data"]["root"] = str(tmp_path / "data")
    cfg["features"]["cache_dir"] = str(tmp_path / "cache")
    cfg["output"]["results_dir"] = str(tmp_path / "results")
    cfg["models"]["lightgbm"]["n_estimators"] = 50
    res = run(cfg)
    pol = res["policies"]
    assert pol["perfect foresight (upper bound)"]["%_of_max_profit"] == 100
    assert all(p["profit"] <= pol["perfect foresight (upper bound)"]["profit"] + 1e-6 for p in pol.values())
    assert (tmp_path / "results" / "inventory_plan_test.csv").exists()
