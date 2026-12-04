"""End-to-end smoke test on a tiny generated dataset."""

import json

from fashion_studio.config import load_config
from fashion_studio.forecasting.data import load_split
from fashion_studio.forecasting.sample_data import generate
from fashion_studio.forecasting.train import run


def test_sample_data_matches_visuelle_layout(tmp_path):
    generate(tmp_path, n_products=60, seed=1)
    for f in ["stfore_train.csv", "stfore_test.csv", "vis2_gtrends_data.csv"]:
        assert (tmp_path / f).exists()
    data = load_split(tmp_path, "stfore_train.csv")
    assert data.sales.shape[1] == 12
    assert data.df["external_code"].is_unique
    assert (tmp_path / "images" / data.df["image_path"].iloc[0]).exists()


def test_training_pipeline_runs_and_beats_global_mean(tmp_path):
    generate(tmp_path / "data", n_products=400, seed=3)
    cfg = load_config()
    cfg["data"]["root"] = str(tmp_path / "data")
    cfg["features"]["cache_dir"] = str(tmp_path / "cache")
    cfg["output"]["results_dir"] = str(tmp_path / "results")
    cfg["models"]["lightgbm"]["n_estimators"] = 100

    report = run(cfg)

    m = report["metrics"]
    assert set(m) >= {"global_mean", "store_scaled_mean", "category_mean", "knn_analog", "lightgbm", "hybrid_lgbm_knn"}
    assert m["lightgbm"]["WAPE_total"] < m["global_mean"]["WAPE_total"]
    saved = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert saved["best_model"] in m
    assert (tmp_path / "results" / "forecaster.joblib").exists()


def test_ablation_runs(tmp_path):
    from fashion_studio.forecasting.ablation import run as run_ablation

    generate(tmp_path / "data", n_products=300, seed=4)
    cfg = load_config()
    cfg["data"]["root"] = str(tmp_path / "data")
    cfg["features"]["cache_dir"] = str(tmp_path / "cache")
    cfg["output"]["results_dir"] = str(tmp_path / "results")
    cfg["models"]["lightgbm"]["n_estimators"] = 50
    table = run_ablation(cfg)
    assert "  without images" in table.index
    assert (tmp_path / "results" / "ablation.md").exists()
