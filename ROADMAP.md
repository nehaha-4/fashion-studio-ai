# Roadmap (about 7 weeks)

## Week 1: Forecasting core ✅
- [x] Repo structure, config, tests
- [x] Sample data generator in VISUELLE 2.0 layout
- [x] Baselines: global mean, category mean, kNN analogs
- [x] LightGBM direct model + quantile models (P10/P50/P90)
- [x] Hybrid: LightGBM total × kNN curve shape
- [x] Request VISUELLE 2.0 access and run with CLIP embeddings
- [x] Fix leakage (season split on raw sales), per-store Tweedie model, store-scaled baseline, ablation
- [ ] EDA notebook: sales curves by category, trend vs. sales correlation, example analogs

## Week 2: Better forecasting
- [x] Conformal-style calibration: P10–P90 covers 80.0%
- [ ] Small multimodal neural model (image + attributes + raw 52-week trends), compare with GTM-Transformer numbers from the paper
- [ ] MLflow experiment tracking
- [ ] Update README results table with real numbers

## Week 3: Inventory optimizer (`src/fashion_studio/inventory`) ✅
- [x] Newsvendor model: order quantity from the demand distribution, unit cost, price, salvage value
- [x] Size-curve allocation (XS–XL), configurable curve
- [x] Safety stock + reorder point for in-season restocking
- [x] Backtest: +13.7% profit vs. naive orders, sensitivity across 5 cost scenarios

## Week 4: Design studio (`src/fashion_studio/studio`)
- [ ] Text-to-design with SDXL (or SDXL-Turbo for speed) via diffusers
- [ ] Sketch-to-design with ControlNet (scribble / lineart)
- [ ] Recolor / pattern swap for colourway variations
- [ ] Automatic attribute tagging with CLIP zero-shot (category, color, fabric look)
- [ ] Tech pack PDF export

## Week 5: Integration (`src/fashion_studio/api`)
- [ ] FastAPI: `/designs`, `/forecast`, `/inventory-plan`
- [ ] PostgreSQL for designs, forecasts, plans
- [ ] Background jobs (Celery/Redis) for image generation
- [ ] Auth + roles (designer, merchandiser, admin) and audit log

## Week 6: Dashboard
- [ ] Design gallery with predicted demand on each card
- [ ] "What-if": change color/fabric → forecast updates live
- [ ] Inventory health view: overstock / stockout risk per SKU

## Week 7: Ship it
- [ ] Docker Compose for the full stack
- [ ] Hosted demo (Hugging Face Spaces / Render)
- [ ] 2-minute demo video + GIF in README
- [ ] Resume bullets with real metrics
