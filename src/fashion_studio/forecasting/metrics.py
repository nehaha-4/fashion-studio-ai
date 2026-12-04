"""Forecast metrics used in the VISUELLE papers plus a few for inventory planning."""

from __future__ import annotations

import numpy as np


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (%), computed over all weeks of all products."""
    return float(np.abs(y_true - y_pred).sum() / max(np.abs(y_true).sum(), 1e-9) * 100)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.abs(y_true - y_pred).mean())


def total_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """WAPE on each product's 12-week total: what matters for how many units to produce."""
    return wape(y_true.sum(axis=1), y_pred.sum(axis=1))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Positive = over-forecasting (overstock risk), negative = under-forecasting (stockouts)."""
    return float((y_pred.sum() - y_true.sum()) / max(y_true.sum(), 1e-9) * 100)


def interval_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Share of products whose true total falls inside [lo, hi] (%)."""
    return float(((y_true >= lo) & (y_true <= hi)).mean() * 100)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.maximum(q * diff, (q - 1) * diff).mean())


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "WAPE_weekly": wape(y_true, y_pred),
        "MAE_weekly": mae(y_true, y_pred),
        "WAPE_total": total_wape(y_true, y_pred),
        "Bias_%": bias(y_true, y_pred),
    }
