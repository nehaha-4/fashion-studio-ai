# Fashion Studio AI

**Design a garment → predict how it will sell → know how many to make, before production.**

An AI digital fashion studio connected to a new-product demand forecaster and an inventory optimizer.
Fast-fashion brands lose money on overstock (unsold units marked down) and stockouts (lost sales).
The hard part is that a **new design has no sales history**, so this project forecasts demand from
what the product *looks like*, its attributes, and pre-release Google Trends signals.

```
 ┌──────────────────┐     ┌────────────────────┐     ┌──────────────────────┐     ┌─────────────────┐
 │  Design Studio   │ ──► │ Attribute + image  │ ──► │  Demand forecaster   │ ──► │   Inventory     │
 │ text/sketch → AI │     │ features (CLIP)    │     │  12-week curve +     │     │   optimizer     │
 │ design, recolor  │     │ + Google Trends    │     │  P10 / P50 / P90     │     │ order qty, size │
 └──────────────────┘     └────────────────────┘     └──────────────────────┘     │ split, restock  │
                                                                                   └─────────────────┘
```

## Status

| Phase | Module | Status |
|---|---|---|
| 1 | New-product demand forecasting (`src/fashion_studio/forecasting`) | ✅ done |
| 2 | Inventory optimizer: calibrated demand ranges, newsvendor orders, size split, restock, profit backtest (`src/fashion_studio/inventory`) | ✅ done |
| 3 | Design studio: text/sketch-to-design, recolor, attribute tagging | ⏳ next |
| 4 | Integration: new design → forecast → order recommendation (FastAPI) | ⏳ |
| 5 | Dashboard + Docker + demo | ⏳ |

See [ROADMAP.md](ROADMAP.md) for the week-by-week plan.

## Phase 1: demand forecasting

**Task:** given a product that has never been sold, predict its weekly sales for the first 12 weeks.

**Setup.** VISUELLE 2.0 `sales.csv`: 5,355 real fast-fashion products sold across 110 stores.
Train on every product from the 2017–2018 seasons (3,455), test on **every 2019 product (1,900)**.
The model never sees a single sale of a test product, so this is a true cold-start test.

**Key design choice: predict sales per store.** Total demand mostly scales with how many stores a
product launches in, which a merchandiser decides before release. So the models predict *weekly
sales per store* and multiply by the store count. A simple "average per-store sales × stores"
baseline is included so the model has to prove it learned something about the **design itself**.

**Models**

| Model | Idea |
|---|---|
| `global_mean` | Every product gets the average curve |
| `category_mean` | Average curve of past products in the same category |
| `store_scaled_mean` | Average weekly sales per store × number of launch stores (the strong baseline) |
| `knn_analog` | "Similar past products sold like this": per-store curves of the most similar past designs (image + attributes) |
| `lightgbm` | Tweedie LightGBM per week on sales-per-store, using attributes, image features, Google Trends and release seasonality; quantile models give P10/P50/P90 |
| `hybrid_lgbm_knn` | LightGBM predicts **how much**, kNN analogs predict **when** (curve shape) |

**Metrics:** WAPE over all weeks (the VISUELLE benchmark metric), WAPE on the 12-week total (what
matters for production quantity), bias (+ = overstock risk, − = stockout risk), P10–P90 coverage.

### Results on VISUELLE 2.0 (1,900 unseen 2019 products, CLIP image features)

|                   | WAPE weekly | MAE weekly | WAPE total | Bias % |
|:------------------|------------:|-----------:|-----------:|-------:|
| **lightgbm**      | **37.25** | **10.51** | 25.44 | -11.03 |
| hybrid_lgbm_knn   | 38.92 | 10.98 | 25.44 | -11.03 |
| knn_analog        | 39.28 | 11.08 | **25.41** | **-6.18** |
| store_scaled_mean | 39.46 | 11.13 | 28.77 | -15.87 |
| category_mean     | 86.11 | 24.29 | 81.72 | -15.50 |
| global_mean       | 86.78 | 24.48 | 82.59 | -17.97 |

- Against the strong store-scaled baseline, LightGBM cuts **total-demand error by 11.6%**
  (28.8% → 25.4%) and **under-forecasting bias by 31%** (−15.9% → −11.0%).
- The P10–P90 demand interval contains the true 12-week total for **75.5%** of products (target: 80%).

**Image features matter: CLIP vs. a simple colour histogram**

| Image features | LightGBM WAPE weekly | LightGBM WAPE total | kNN analog WAPE total |
|:--|--:|--:|--:|
| Colour histogram | 37.87 | 26.31 | 27.18 |
| **CLIP ViT-B-32** | **37.25** | **25.44** | **25.41** |

With CLIP, "visually similar past products" are genuinely similar designs, so the kNN analog
model improves most: how look-alike designs sold is a strong signal for a new one.

**Feature ablation with CLIP** (remove one group, retrain; higher WAPE = that group helps):

| Removed | WAPE weekly | WAPE total |
|:--|--:|--:|
| nothing (all features) | 37.25 | 25.44 |
| image features (CLIP) | 38.58 | 27.26 |
| calendar (release week) | 38.23 | 25.95 |
| Google Trends summary features | 37.48 | 25.36 |
| attributes (category / colour / fabric) | 37.41 | 25.52 |

- **Images are the most valuable input:** removing them raises total error by 1.8 points
  (with a colour histogram, removing images cost only 0.9).
- **CLIP makes the hand-labelled attributes almost redundant.** The image already encodes
  category, colour and fabric look, which is useful for designs coming out of the studio, where
  attributes may not be labelled yet.
- Summary Google Trends statistics are neutral. In the published work, trends add value only
  when the raw 52-week series feeds a neural model, which is on the roadmap.

**Lessons learned building this (things that went wrong first):**
- VISUELLE 2.0's `stfore_*` files are built for a different task: 503 of 749 "test" products also
  appear in training, and sales are scaled by 1/53. Using them gave meaningless results, so the
  split is now built from raw `sales.csv` by season.
- Giving the store count to LightGBM as a feature *hurt*: 2019 products launch in more stores
  (avg. 23 vs. 18) and tree models cannot extrapolate beyond the training range. Predicting
  per-store sales and multiplying fixes this.
- Training on log-sales under-forecast badly; the Tweedie objective predicts the mean directly.
- Returns appear as negative sales (0.3% of rows); demand is units sold, so they are counted as 0.

**Known limitation:** seasons overlap in time, so ~5–15% of test products release before the last
training products. The model can see their pre-release Google Trends data, but never any of their sales.

## Phase 2: inventory optimizer

**Task:** turn forecasts into decisions. How many units of each new product should we make
before the season, how should they split across sizes, and when should we restock?

**How it works**
1. **Calibrated demand range.** Out-of-fold forecasts on the training products give the model's
   real error distribution (log-ratio residuals). Applied to a new forecast, this gives any demand
   quantile, a form of conformal calibration. The P10–P90 range now contains the actual demand for
   **80.0%** of test products (target 80%, up from 75.5% with raw quantile models).
2. **Newsvendor order.** Missing a sale loses (price − cost); a leftover loses (cost − clearance value).
   The profit-maximising order is the demand quantile at the critical ratio
   (price − cost) / (price − clearance). With the default economics that ratio is 0.867, i.e. order the P87 demand.
3. **Size split** across XS–XL with exact largest-remainder rounding (configurable size curve).
4. **Restock week:** the first week projected stock falls to the reorder point (lead-time demand + safety stock).

**Economics.** Product prices are VISUELLE 2.0's real (anonymised, relative) prices, and the 9.9%
average discount on units sold is measured from the dataset's real markdown series. Unit cost (38%
of full price) and clearance value (30%) are assumptions, so a sensitivity check is included.

### Profit backtest: 1,900 unseen 2019 products

Every policy places one order per product before the season; profit is computed against actual sales.

| Policy | Profit (% of max possible) | Leftover stock | Lost sales | Fill rate |
|:--|--:|--:|--:|--:|
| Baseline: order the store-scaled forecast | 77.2% | 7.7% | 22.3% | 77.7% |
| Baseline + newsvendor | 84.5% | 20.3% | 12.3% | 87.7% |
| Model: order the forecast | 81.2% | 8.1% | 18.2% | 81.8% |
| **Model + newsvendor (this project)** | **87.8%** | 20.9% | **8.7%** | **91.3%** |
| Perfect foresight (upper bound) | 100% | 0% | 0% | 100% |

- **+13.7% profit** vs. ordering the baseline forecast, and lost sales fall from 22.3% to 8.7%.
- **+3.9% profit purely from the better forecast** (same newsvendor rule on both forecasts).
- More leftover stock is the deliberate trade-off: with clearance at 30% and cost at 38%,
  a leftover unit costs far less than a missed sale.

**Sensitivity** (profit uplift of this project's policy):

| Unit cost | Clearance value | Critical ratio | vs. baseline forecast | vs. baseline + newsvendor |
|--:|--:|--:|--:|--:|
| 30% | 15% | 0.800 | +10.7% | +5.0% |
| **38%** | **30%** | **0.867** | **+13.7%** | **+3.9%** |
| 45% | 10% | 0.563 | +4.4% | +5.8% |
| 50% | 40% | 0.800 | +10.7% | +5.0% |
| 35% | 5% | 0.647 | +5.9% | +6.0% |

The policy wins in every scenario; the uplift is largest when lost sales cost more than overstock,
which is typical in fashion.

*Backtest uses CLIP image features (with colour histograms: +13.2% profit, +3.4% from the forecast).*

**Limitations:** observed sales are capped by available stock, so true demand for sold-out
products is under-counted (this makes all policies look worse, not better). Size split and restock
are planning outputs, not backtested, because VISUELLE 2.0 has no size-level or intra-season stock decisions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 1. Generate sample data in the VISUELLE 2.0 layout (runs in seconds, no download)
python -m fashion_studio.forecasting.sample_data --out data/raw/sample

# 2. Train + evaluate every model
python -m fashion_studio.forecasting.train

# 3. Feature ablation (which inputs help?)
python -m fashion_studio.forecasting.ablation

# 4. Inventory profit backtest + order plan (results/inventory_plan_test.csv)
python -m fashion_studio.inventory.backtest

# 5. Tests
pytest -q
```

Outputs land in `results/`: `metrics.json`, `metrics.md`, `test_predictions.csv`
(per-product actual vs. predicted totals and P10/P50/P90), `feature_importance.csv`, `forecaster.joblib`.

## Using the real dataset (VISUELLE 2.0)

1. Request the dataset via the form linked in the official repo:
   <https://github.com/HumaticsLAB/visuelle2.0-code>
2. Extract it anywhere outside the repo (e.g. `C:\data\visuelle2`) so the folder contains
   `sales.csv`, `vis2_gtrends_data.csv` and `images/`. Never commit the data.
3. Install CLIP and train:
   ```bash
   pip install -r requirements-clip.txt
   python -m fashion_studio.forecasting.train --data-root C:\data\visuelle2 --embedder clip
   ```
   CLIP embeddings are cached in `data/processed/`, so only the first run is slow.
   A GPU helps but is not required (Google Colab works well).

Please cite the dataset authors if you publish results:
Skenderi et al., *The multi-modal universe of fast-fashion: the Visuelle 2.0 benchmark*, CVPRW 2022.

## Project structure

```
fashion-studio-ai/
├── configs/config.yaml            # data paths, embedder, model params
├── src/fashion_studio/
│   ├── forecasting/
│   │   ├── sample_data.py         # synthetic data in VISUELLE 2.0 format
│   │   ├── data.py                # load + aggregate store rows to products
│   │   ├── features.py            # trends, calendar, image embeddings (color hist / CLIP)
│   │   ├── models.py              # baselines, kNN analogs, per-store Tweedie LightGBM, hybrid
│   │   ├── ablation.py            # feature-group ablation
│   │   ├── inspect_data.py        # dataset sanity report
│   │   ├── metrics.py             # WAPE, MAE, bias, coverage, pinball loss
│   │   └── train.py               # train + evaluate + save
│   ├── inventory/
│   │   ├── demand.py              # out-of-fold calibrated demand distributions
│   │   ├── policy.py              # newsvendor order, size split, restock week, plan
│   │   └── backtest.py            # profit backtest + sensitivity
│   ├── studio/                    # Phase 3
│   └── api/                       # Phase 4
├── tests/
├── notebooks/                     # EDA and experiments
└── results/                       # metrics and predictions (git-ignored)
```

## What I'd improve next

- Reduce the remaining under-forecasting bias (−11%)
- Correct for censored demand (sold-out products) using the restock data with conformal prediction
- Multimodal transformer that reads the raw 52-week trend series (GTM-Transformer style)
- Size-level forecasts instead of product-level totals
