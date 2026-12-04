"""Forecasting models for brand-new products (no sales history).

All models share one interface:
    fit(feats: dict, Y: (n, horizon)) -> self
    predict(feats: dict) -> (n, horizon)

`feats` is the dict produced by FeatureBuilder (keys: tab, attrs, emb, gt, n_stores, ...).

Key design choice: total demand scales with how many stores a product launches in
(a planning decision known before release). Models therefore predict SALES PER STORE
and multiply by the store count. That way the models must learn what makes a design
sell better or worse, instead of re-learning "more stores = more sales".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


class GlobalMean:
    """Every new product gets the average sales curve. The floor every model must beat."""

    name = "global_mean"

    def fit(self, feats, Y):
        self.curve_ = Y.mean(axis=0)
        return self

    def predict(self, feats):
        return np.tile(self.curve_, (len(feats["tab"]), 1))


class StoreScaledMean:
    """Average weekly sales per store x number of launch stores. A strong, simple baseline:
    any real model must beat this to show it learned something about the design itself."""

    name = "store_scaled_mean"

    def fit(self, feats, Y):
        self.rate_ = (Y / feats["n_stores"][:, None]).mean(axis=0)
        return self

    def predict(self, feats):
        return self.rate_[None, :] * feats["n_stores"][:, None]


class AttributeMean:
    """Average curve of past products with the same category (falls back to global mean)."""

    name = "category_mean"

    def __init__(self, column: str = "category"):
        self.column = column

    def fit_df(self, df_train: pd.DataFrame, Y: np.ndarray):
        groups = pd.DataFrame(Y).groupby(df_train[self.column].to_numpy()).mean()
        self.table_ = {k: v.to_numpy() for k, v in groups.iterrows()}
        self.global_ = Y.mean(axis=0)
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return np.vstack([self.table_.get(v, self.global_) for v in df[self.column]])


class KNNAnalog:
    """"Similar past products sold like this": weighted average of the k most similar curves.

    Similarity = cosine on [image embedding | attribute one-hot], which mirrors how a
    merchandiser picks "analog" products when planning a new line.
    """

    name = "knn_analog"

    def __init__(self, k: int = 10, image_weight: float = 1.0, attr_weight: float = 1.0):
        self.k = k
        self.image_weight = image_weight
        self.attr_weight = attr_weight

    def _space(self, feats):
        emb = (feats["emb"] - self.mu_) / self.sd_
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        attrs = feats["attrs"] / (np.linalg.norm(feats["attrs"], axis=1, keepdims=True) + 1e-9)
        z = np.hstack([self.image_weight * emb, self.attr_weight * attrs])
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)

    def fit(self, feats, Y):
        self.Y_ = Y
        self.R_ = Y / feats["n_stores"][:, None]          # per-store sales curves
        self.mu_ = feats["emb"].mean(axis=0)
        self.sd_ = feats["emb"].std(axis=0) + 1e-6
        self.Z_ = self._space(feats)
        return self

    def neighbors(self, feats):
        sims = self._space(feats) @ self.Z_.T
        idx = np.argsort(-sims, axis=1)[:, : self.k]
        return idx, np.take_along_axis(sims, idx, axis=1)

    def predict(self, feats):
        idx, sims = self.neighbors(feats)
        w = np.clip(sims, 1e-3, None)
        w = w / w.sum(axis=1, keepdims=True)
        rate = np.einsum("nk,nkh->nh", w, self.R_[idx])
        return rate * feats["n_stores"][:, None]


class LGBMRate:
    """LightGBM with a Tweedie objective on weekly SALES PER STORE, one model per week.

    - Tweedie suits sales data (many small counts, a few big sellers) and predicts the mean
      directly, so no log-transform bias correction is needed.
    - Rows are weighted by store count, so products sold widely count more.
    - Quantile models on the 12-week per-store total give P10/P50/P90 demand for the
      inventory optimizer (Phase 2).
    The store count is deliberately NOT an input feature: test products launch in more stores
    than training products, and tree models cannot extrapolate beyond the training range.
    """

    name = "lightgbm"

    def __init__(self, params: dict | None = None, quantiles=(0.1, 0.5, 0.9), seed: int = 21,
                 tweedie_variance_power: float = 1.3):
        self.params = {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31,
                       "min_child_samples": 10, "subsample": 0.8, "subsample_freq": 1,
                       "colsample_bytree": 0.8, "random_state": seed, "verbose": -1}
        self.params.update(params or {})
        self.params.setdefault("subsample_freq", 1)
        self.quantiles = tuple(quantiles)
        self.tvp = tweedie_variance_power

    def fit(self, feats, Y):
        X, ns = feats["tab"], feats["n_stores"]
        R = np.clip(Y, 0, None) / ns[:, None]
        self.models_ = [
            LGBMRegressor(objective="tweedie", tweedie_variance_power=self.tvp, **self.params)
            .fit(X, R[:, h], sample_weight=ns)
            for h in range(Y.shape[1])
        ]
        total_rate = R.sum(axis=1)
        self.q_models_ = {
            q: LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, total_rate)
            for q in self.quantiles
        }
        return self

    def predict(self, feats):
        X = feats["tab"]
        rate = np.column_stack([m.predict(X) for m in self.models_]).clip(0)
        return rate * feats["n_stores"][:, None]

    def predict_total_quantiles(self, feats) -> dict[float, np.ndarray]:
        X = feats["tab"]
        qs = sorted(self.q_models_)
        stacked = np.column_stack([self.q_models_[q].predict(X).clip(0) for q in qs])
        stacked = np.sort(stacked, axis=1) * feats["n_stores"][:, None]  # monotone P10<=P50<=P90
        return {q: stacked[:, i] for i, q in enumerate(qs)}

    def feature_importance(self, names: list[str]) -> pd.Series:
        imp = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(imp, index=names).sort_values(ascending=False)


class HybridTotalShape:
    """LightGBM predicts HOW MUCH (12-week total), kNN analogs predict WHEN (curve shape)."""

    name = "hybrid_lgbm_knn"

    def __init__(self, lgbm: LGBMRate, knn: KNNAnalog):
        self.lgbm = lgbm
        self.knn = knn

    def fit(self, feats, Y):  # components are fitted outside
        return self

    def predict(self, feats):
        total = self.lgbm.predict(feats).sum(axis=1)
        idx, sims = self.knn.neighbors(feats)
        curves = self.knn.Y_[idx]
        shapes = curves / (curves.sum(axis=2, keepdims=True) + 1e-9)
        w = np.clip(sims, 1e-3, None)
        w = w / w.sum(axis=1, keepdims=True)
        shape = np.einsum("nk,nkh->nh", w, shapes)
        shape = shape / (shape.sum(axis=1, keepdims=True) + 1e-9)
        return shape * total[:, None]
