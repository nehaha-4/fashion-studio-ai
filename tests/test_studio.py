"""Studio tests. Image generation is replaced by a fake model (no GPU needed in tests)."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fashion_studio.config import load_config
from fashion_studio.forecasting.sample_data import generate
from fashion_studio.studio.generate import build_prompt, prepare_sketch
from fashion_studio.studio.recolor import garment_mask, recolor
from fashion_studio.studio.scorer import DesignScorer
from fashion_studio.studio.tagger import AttributeTagger


def garment(color=(200, 30, 40)):
    img = Image.new("RGB", (128, 128), (250, 250, 250))
    ImageDraw.Draw(img).rectangle([30, 20, 98, 110], fill=color)
    return img


def test_recolor_changes_garment_keeps_background():
    src = garment()
    out = np.asarray(recolor(src, "blue")).astype(int)
    mask = garment_mask(src)
    assert np.all(out[~mask] == np.asarray(src).astype(int)[~mask])   # non-garment pixels untouched
    assert mask.mean() > 0.3
    g = out[mask].mean(axis=0)
    assert g[2] > g[0]                                      # garment is now blue-ish, not red


def test_prepare_sketch_makes_white_lines_on_black():
    sk = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(sk).line([(20, 20), (180, 180)], fill="black", width=6)
    arr = np.asarray(prepare_sketch(sk).convert("L"))
    assert arr.shape == (512, 512)
    assert (arr == 0).mean() > 0.9 and (arr == 255).any()


def test_build_prompt_puts_garment_only_first():
    p = build_prompt("with puff sleeves", category="long dress", color="red", fabric="cotton")
    assert p.startswith("flat lay product photo of a single red cotton long dress with puff sleeves")
    assert "no person" in p and "white background" in p


def test_recolor_works_on_grey_background():
    src = Image.new("RGB", (128, 128), (200, 200, 205))
    ImageDraw.Draw(src).rectangle([30, 20, 98, 110], fill=(240, 240, 240))
    out = np.asarray(recolor(src, "red")).astype(int)
    assert np.all(out[5, 5] == [200, 200, 205])            # background untouched
    assert out[60, 60, 0] > out[60, 60, 2] + 60            # garment turned red


class FakeEmbedder:
    """Stands in for CLIP: image embeddings from mean colour, text embeddings from colour words."""
    name = "fake"
    palette = {"red": [1, 0, 0], "blue": [0, 0, 1], "green": [0, 1, 0]}

    def embed(self, paths):
        out = []
        for p in paths:
            a = np.asarray(Image.open(p).convert("RGB"), dtype=float) / 255
            fg = a.mean(axis=2) < 0.95
            out.append(a[fg].mean(axis=0) if fg.any() else a.reshape(-1, 3).mean(axis=0))
        return np.array(out, dtype=np.float32)

    def embed_text(self, texts):
        vecs = []
        for t in texts:
            v = next((np.array(c, float) for k, c in self.palette.items() if f" {k} " in f" {t} "), np.ones(3) / 3)
            vecs.append(v / np.linalg.norm(v))
        return np.array(vecs, dtype=np.float32)


def test_tagger_picks_matching_colour(tmp_path):
    p = tmp_path / "g.png"
    garment((20, 30, 210)).save(p)
    tagger = AttributeTagger(FakeEmbedder(), {"color": ["red", "blue", "green"], "category": ["dress"], "fabric": ["cotton"]})
    assert tagger.tag([p])[0]["color"] == "blue"


@pytest.fixture(scope="module")
def scorer_path(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("studio")
    generate(tmp / "data", n_products=300, seed=7)
    cfg = load_config()
    cfg["data"]["root"] = str(tmp / "data")
    cfg["features"]["cache_dir"] = str(tmp / "cache")
    cfg["models"]["lightgbm"]["n_estimators"] = 60
    return DesignScorer.build(cfg, verbose=False).save(tmp / "scorer.joblib")


def test_scorer_scores_new_design(scorer_path, tmp_path):
    scorer = DesignScorer.load(scorer_path)
    p = tmp_path / "d.png"
    garment().save(p)
    s = scorer.score(p, "long dress", "red", "cotton", release_date="2020-05-04", n_stores=12)
    assert s.p10 <= s.mean <= s.p90
    assert s.order_qty == sum(s.sizes.values()) and s.order_qty > 0
    assert len(s.weekly_forecast) == 12
    more = scorer.score(p, "long dress", "red", "cotton", release_date="2020-05-04", n_stores=40)
    assert more.mean > s.mean                               # more stores -> more demand


def test_studio_workflows_with_fake_generator(scorer_path, tmp_path):
    from fashion_studio.studio.service import Studio

    fake = lambda prompt, n=4, **kw: [garment((40 * i, 80, 160)) for i in range(n)]
    studio = Studio(scorer_path, out_dir=tmp_path / "out", text_model=fake)
    paths, table, curves = studio.from_text("a dress", n=3, category="long dress", color="red", fabric="cotton")
    assert len(paths) == 3 and all(p.exists() for p in paths)
    assert len(table) == 3 and len(curves) == 36

    paths, table, curves = studio.colourways(garment(), ["black", "white", "red"],
                                             category="long dress", fabric="cotton")
    assert list(table["demand_mean"]) == sorted(table["demand_mean"], reverse=True)
    assert set(table["design"]) == {"black", "white", "red"}
    assert set(curves["design"]) == {"black", "white", "red"}

    class FakeTurbo:
        def __call__(self, prompt, n=4, **kw):
            return [garment() for _ in range(n)]

        def recolor(self, image, prompt, **kw):
            assert "single" in prompt
            return garment((10, 200, 10) if "green" in prompt else (10, 10, 200))

    studio_ai = Studio(scorer_path, out_dir=tmp_path / "out2", text_model=FakeTurbo())
    paths, table, _ = studio_ai.colourways(garment(), ["green", "blue"], category="long dress",
                                           fabric="cotton", method="ai")
    assert len(paths) == 2 and set(table["design"]) == {"green", "blue"}


def test_app_builds(scorer_path, tmp_path):
    gr = pytest.importorskip("gradio")
    from fashion_studio.studio.app import build_app
    from fashion_studio.studio.service import Studio

    app = build_app(Studio(scorer_path, out_dir=tmp_path / "out"))
    assert isinstance(app, gr.Blocks)


def test_scorer_saved_from_command_line_loads_elsewhere(tmp_path):
    """Regression: building via `python -m fashion_studio.studio.scorer` must give a loadable file."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    generate(tmp_path / "data", n_products=200, seed=8)
    out = tmp_path / "cli_scorer.joblib"
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, "-m", "fashion_studio.studio.scorer", "--data-root", str(tmp_path / "data"),
                    "--out", str(out)], check=True, env=env, capture_output=True)
    assert type(DesignScorer.load(out)).__module__ == "fashion_studio.studio.scorer"
