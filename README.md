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

**Models**

| Model | Idea |
|---|---|
| `global_mean` | Every product gets the average curve (the floor to beat) |
| `category_mean` | Average curve of past products in the same category |
| `knn_analog` | "Similar past products sold like this": cosine similarity on image embedding + attributes |
| `lightgbm` | One model per week on attributes, Google Trends features, calendar and image PCA components, plus quantile models for P10/P50/P90 total demand |
| `hybrid_lgbm_knn` | LightGBM predicts **how much** (total), kNN analogs predict **when** (curve shape) |

**Features (all available before release):** category / color / fabric one-hot; Google Trends for
each attribute over the 52 weeks before release (recent level, momentum, slope); release week
seasonality; image embedding (colour-histogram baseline or CLIP).

**Metrics:** WAPE over all weeks (the VISUELLE benchmark metric), WAPE on the 12-week total (what
matters for production quantity), bias (over/under-forecasting), and P10–P90 interval coverage.

### Results

On the bundled **sample data** (1,500 synthetic products, temporal split, colour-histogram embeddings):

|                 | WAPE weekly | MAE weekly | WAPE total | Bias % |
|:----------------|------------:|-----------:|-----------:|-------:|
| hybrid_lgbm_knn | 62.08 | 2.41 | 34.89 | -5.92 |
| lightgbm        | 62.28 | 2.42 | 34.87 | -8.52 |
| category_mean   | 70.46 | 2.74 | 49.99 |  5.36 |
| global_mean     | 70.89 | 2.76 | 51.03 |  4.52 |
| knn_analog      | 71.71 | 2.79 | 48.26 |  6.45 |

The hybrid model cuts total-demand error by **~32% vs. the global-mean baseline**. The most important
features are Google Trends momentum and image components.

> **TODO:** replace this table with results on the real VISUELLE 2.0 dataset using CLIP embeddings.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 1. Generate sample data in the VISUELLE 2.0 layout (runs in seconds, no download)
python -m fashion_studio.forecasting.sample_data --out data/raw/sample

# 2. Train + evaluate every model
python -m fashion_studio.forecasting.train

# 3. Tests
pytest -q
```

Outputs land in `results/`: `metrics.json`, `metrics.md`, `test_predictions.csv`
(per-product actual vs. predicted totals and P10/P50/P90), `feature_importance.csv`, `forecaster.joblib`.

## Using the real dataset (VISUELLE 2.0)

1. Request the dataset via the form linked in the official repo:
   <https://github.com/HumaticsLAB/visuelle2.0-code>
2. Extract it to `data/raw/visuelle2/` so it contains `stfore_train.csv`, `stfore_test.csv`,
   `vis2_gtrends_data.csv` and `images/`.
3. Install CLIP and train:
   ```bash
   pip install -r requirements-clip.txt
   python -m fashion_studio.forecasting.train --data-root data/raw/visuelle2 --embedder clip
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
│   │   ├── models.py              # baselines, kNN analogs, LightGBM, hybrid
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

- Calibrate the P10–P90 interval (currently under-covers) with conformal prediction
- Multimodal transformer that reads the raw 52-week trend series (GTM-Transformer style)
- Size-level forecasts instead of product-level totals
