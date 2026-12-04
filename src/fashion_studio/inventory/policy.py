"""Inventory decisions: how many units to make, how to split them across sizes, when to restock.

Newsvendor model (the classic single-season ordering problem in fashion):
    price p, unit cost c, salvage value s (what a leftover unit fetches at clearance).
    Under-ordering loses (p - c) per missed sale; over-ordering loses (c - s) per leftover.
    The profit-maximising order is the demand quantile at the critical ratio
        CR = (p - c) / (p - s)
    e.g. p=100, c=38, s=30  ->  CR = 62/70 = 0.886  ->  order the P88.6 demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .demand import ResidualDemand


@dataclass
class Economics:
    unit_cost_ratio: float = 0.38      # production cost as a share of full price
    salvage_ratio: float = 0.30        # leftover units sold at clearance for 30% of full price
    avg_selling_discount: float = 0.099  # real in-season discount on units sold (VISUELLE 2.0)

    def __post_init__(self):
        if not 0 <= self.salvage_ratio < self.unit_cost_ratio < 1 - self.avg_selling_discount:
            raise ValueError("Need 0 <= salvage < cost < realised selling price")

    @property
    def selling_ratio(self) -> float:
        return 1 - self.avg_selling_discount

    @property
    def critical_ratio(self) -> float:
        p, c, s = self.selling_ratio, self.unit_cost_ratio, self.salvage_ratio
        return (p - c) / (p - s)

    def profit(self, order: np.ndarray, demand: np.ndarray, price: np.ndarray) -> np.ndarray:
        """Profit per product for a given order quantity and realised demand."""
        sold = np.minimum(order, demand)
        leftover = order - sold
        return price * (self.selling_ratio * sold + self.salvage_ratio * leftover - self.unit_cost_ratio * order)


def newsvendor_order(forecast_total: np.ndarray, dist: ResidualDemand, econ: Economics) -> np.ndarray:
    """Profit-maximising order quantity per product (rounded to whole units)."""
    return np.round(dist.quantile(forecast_total, econ.critical_ratio))


# --------------------------------------------------------------------------- sizes

DEFAULT_SIZE_CURVE = {"XS": 0.06, "S": 0.22, "M": 0.34, "L": 0.26, "XL": 0.12}


def size_split(total_units: int, curve: dict[str, float] | None = None) -> dict[str, int]:
    """Split an order across sizes with the largest-remainder method (sums exactly to total).

    VISUELLE 2.0 has no size-level sales, so the curve is a configurable assumption; with real
    size history you would estimate one curve per category from past sell-through.
    """
    curve = curve or DEFAULT_SIZE_CURVE
    sizes, shares = list(curve), np.array(list(curve.values()), dtype=float)
    shares = shares / shares.sum()
    raw = shares * int(total_units)
    units = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - units))[: int(total_units) - units.sum()]:
        units[i] += 1
    return dict(zip(sizes, units.tolist()))


# --------------------------------------------------------------------------- restock

def reorder_week(weekly_forecast: np.ndarray, initial_stock: float, lead_time: int = 2,
                 service_level: float = 0.95, weekly_cv: float = 0.6) -> int | None:
    """First week in which projected stock falls to the reorder point, or None if it never does.

    reorder point = expected demand over the lead time + safety stock,
    safety stock  = z(service level) * sigma of lead-time demand.
    """
    z = norm.ppf(service_level)
    stock = float(initial_stock)
    for w in range(len(weekly_forecast)):
        lt = weekly_forecast[w: w + lead_time]
        rop = lt.sum() + z * weekly_cv * np.sqrt(np.sum(lt ** 2))
        if stock <= rop:
            return w
        stock -= weekly_forecast[w]
    return None


def build_plan(products: pd.DataFrame, weekly_forecast: np.ndarray, dist: ResidualDemand,
               econ: Economics, size_curve: dict | None = None, lead_time: int = 2,
               service_level: float = 0.95) -> pd.DataFrame:
    """One row per product: demand range, order quantity, size split and restock week."""
    total = weekly_forecast.sum(axis=1)
    order = newsvendor_order(total, dist, econ)
    plan = products.copy()
    plan["forecast_P10"] = dist.quantile(total, 0.1).round(1)
    plan["forecast_mean"] = total.round(1)
    plan["forecast_P90"] = dist.quantile(total, 0.9).round(1)
    plan["order_qty"] = order.astype(int)
    splits = [size_split(q, size_curve) for q in order]
    for size in (size_curve or DEFAULT_SIZE_CURVE):
        plan[f"size_{size}"] = [s[size] for s in splits]
    plan["reorder_week"] = [reorder_week(f, q, lead_time, service_level) for f, q in zip(weekly_forecast, order)]
    return plan
