"""Calibrated demand distributions from point forecasts.

A point forecast says "we expect 120 units". Ordering needs more: "how likely is demand
above 150?". We get that from the model's own past errors:

1. Out-of-fold (OOF): split the TRAINING products into 5 folds, train on 4, forecast the 5th.
   Every training product then has an honest forecast made without seeing its sales.
2. Store the log-ratio errors  r = ln((actual + 1) / (forecast + 1)).
3. For a new product, the q-quantile of demand = (forecast + 1) * exp(quantile_q(r)) - 1.

This is a form of conformal calibration: the intervals are as wide as the model's real
errors, so P10-P90 should contain the actual demand about 80% of the time.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.model_selection import KFold


def oof_totals(make_model: Callable[[], object], feats: dict, Y: np.ndarray,
               n_splits: int = 5, seed: int = 21) -> np.ndarray:
    """Out-of-fold 12-week total forecasts for every training product."""
    out = np.zeros(len(Y))
    for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(Y):
        sub = lambda idx: {k: v[idx] for k, v in feats.items()}
        model = make_model().fit(sub(tr), Y[tr])
        out[va] = model.predict(sub(va)).sum(axis=1)
    return out


class ResidualDemand:
    """Empirical demand distribution: point forecast x distribution of past log-errors."""

    def fit(self, forecast_total: np.ndarray, actual_total: np.ndarray) -> "ResidualDemand":
        self.r_ = np.log((np.clip(actual_total, 0, None) + 1) / (np.clip(forecast_total, 0, None) + 1))
        return self

    def quantile(self, forecast_total: np.ndarray, q: float | np.ndarray) -> np.ndarray:
        shift = np.quantile(self.r_, q)
        return np.clip((np.clip(forecast_total, 0, None) + 1) * np.exp(shift) - 1, 0, None)

    def samples(self, forecast_total: np.ndarray) -> np.ndarray:
        """(n_products, n_residuals) demand scenarios, used for expected-profit calculations."""
        return np.clip((forecast_total[:, None] + 1) * np.exp(self.r_[None, :]) - 1, 0, None)
