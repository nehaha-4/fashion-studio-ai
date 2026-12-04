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
| 2 | Inventory optimizer: newsvendor order quantity, size curves, restock | ⏳ next |
| 3 | Design studio: text/sketch-to-design, recolor, attribute tagging | ⏳ |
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

# 4. Tests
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
│   ├── inventory/                 # Phase 2
│   ├── studio/                    # Phase 3
│   └── api/                       # Phase 4
├── tests/
├── notebooks/                     # EDA and experiments
└── results/                       # metrics and predictions (git-ignored)
```

## What I'd improve next

- Calibrate the P10–P90 interval (75.5% coverage, target 80%); reduce the remaining under-forecasting bias (−11%) with conformal prediction
- Multimodal transformer that reads the raw 52-week trend series (GTM-Transformer style)
- Size-level forecasts instead of product-level totals
