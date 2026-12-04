"""The studio workflow in one place: generate -> tag -> forecast -> order plan.

Used by both the command-line tool (cli.py) and the web app (app.py).
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from PIL import Image

from ..config import resolve
from .recolor import recolor
from .scorer import DEFAULT_PATH, DesignScore, DesignScorer
from .tagger import AttributeTagger


class Studio:
    def __init__(self, scorer_path: str | Path = DEFAULT_PATH, out_dir: str | Path = "results/studio",
                 text_model=None, sketch_model=None):
        self.scorer = DesignScorer.load(scorer_path)
        emb = self.scorer.builder.embedder
        self.tagger = AttributeTagger(emb, self.scorer.vocab) if hasattr(emb, "embed_text") else None
        self.out_dir = resolve(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._text, self._sketch = text_model, sketch_model

    # lazy-loaded generators (importing diffusers is slow, and the sketch model is big)
    @property
    def text_model(self):
        if self._text is None:
            from .generate import TextToDesign
            self._text = TextToDesign()
        return self._text

    @property
    def sketch_model(self):
        if self._sketch is None:
            from .generate import SketchToDesign
            self._sketch = SketchToDesign()
        return self._sketch

    @property
    def vocab(self) -> dict[str, list[str]]:
        return self.scorer.vocab

    # ------------------------------------------------------------------ helpers
    def _save(self, images: list[Image.Image], tag: str) -> list[Path]:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        paths = []
        for i, img in enumerate(images):
            p = self.out_dir / f"{stamp}_{tag}_{i + 1}.png"
            img.convert("RGB").save(p)
            paths.append(p)
        return paths

    def _attributes(self, paths: list[Path], category=None, color=None, fabric=None) -> list[dict]:
        """User-chosen attributes win; anything left blank is filled by CLIP tagging."""
        fixed = {"category": category or None, "color": color or None, "fabric": fabric or None}
        if all(fixed.values()) or self.tagger is None:
            fallback = {a: (v or self.vocab[a][0]) for a, v in fixed.items()}
            return [dict(fallback) for _ in paths]
        tags = self.tagger.tag(paths)
        return [{a: (fixed[a] or t[a]) for a in fixed} for t in tags]

    def _score(self, paths, attrs, plan: dict) -> tuple[list[DesignScore], pd.DataFrame, pd.DataFrame]:
        scores = self.scorer.score_many(paths, attrs, **plan)
        table = pd.DataFrame([{"design": p.stem.split("_", 2)[-1], **s.as_row()} for p, s in zip(paths, scores)])
        curves = pd.DataFrame([{"design": table["design"][i], "week": w + 1, "units": float(u)}
                               for i, s in enumerate(scores) for w, u in enumerate(s.weekly_forecast)])
        return scores, table, curves

    # ------------------------------------------------------------------ workflows
    def from_text(self, prompt: str, n: int = 4, steps: int = 4, seed: int = 0,
                  category=None, color=None, fabric=None, **plan):
        from .generate import build_prompt

        full = build_prompt(prompt, category, color, fabric)
        images = self.text_model(full, n=n, steps=steps, seed=seed)
        paths = self._save(images, "text")
        attrs = self._attributes(paths, category, color, fabric)
        return (paths, *self._score(paths, attrs, plan)[1:])

    def from_sketch(self, sketch: Image.Image, prompt: str, n: int = 1, steps: int = 20, seed: int = 0,
                    category=None, color=None, fabric=None, **plan):
        from .generate import build_prompt

        full = build_prompt(prompt, category, color, fabric)
        images = self.sketch_model(sketch, full, n=n, steps=steps, seed=seed)
        paths = self._save(images, "sketch")
        attrs = self._attributes(paths, category, color, fabric)
        return (paths, *self._score(paths, attrs, plan)[1:])

    def colourways(self, image: Image.Image, colors: list[str], category=None, fabric=None,
                   method: str = "exact", description: str = "", **plan):
        """Recolour one design in every requested colour, then rank colourways by predicted demand.

        method="exact": pixel recolour that keeps every detail (best for garments that stand out
        from the background). method="ai": SD-Turbo redraws the design in each colour (handles
        white or complex garments, but small details may change).
        """
        base_path = self._save([image], "colourway-source")[0]
        base = self._attributes([base_path], category, None, fabric)[0]
        if method == "ai":
            from .generate import build_prompt

            images = [self.text_model.recolor(image, build_prompt(description, base["category"], c, base["fabric"]))
                      for c in colors]
        else:
            images = [recolor(image, c) for c in colors]
        paths = self._save(images, "colourway")
        attrs = [{"category": base["category"], "color": c, "fabric": base["fabric"]} for c in colors]
        _, table, curves = self._score(paths, attrs, plan)
        table["design"] = colors
        curves["design"] = curves["design"].map(dict(zip([p.stem.split("_", 2)[-1] for p in paths], colors)))
        order = table.sort_values("demand_mean", ascending=False).index
        return [paths[i] for i in order], table.loc[order].reset_index(drop=True), curves
