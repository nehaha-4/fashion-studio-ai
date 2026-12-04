"""Zero-shot attribute tagging with CLIP: which category / colour / fabric does a design look like?

New designs from the studio have no labels. CLIP compares the image with a short text for
every value in the forecaster's own vocabulary (the categories, colours and fabrics it was
trained on), so the tags are always values the forecaster understands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TEMPLATES = {
    "category": "a product photo of a {}",
    "color": "a product photo of a {} garment",
    "fabric": "a product photo of a garment made of {}",
}


class AttributeTagger:
    def __init__(self, embedder, vocab: dict[str, list[str]]):
        """`embedder` needs embed(paths) and embed_text(texts) (ClipEmbedder has both)."""
        self.embedder = embedder
        self.vocab = vocab
        self.text_emb = {a: embedder.embed_text([TEMPLATES[a].format(v) for v in vals])
                         for a, vals in vocab.items() if a in TEMPLATES}

    def tag(self, image_paths: list[str | Path], top_k: int = 3) -> list[dict]:
        img = self.embedder.embed([Path(p) for p in image_paths])
        img = img / (np.linalg.norm(img, axis=1, keepdims=True) + 1e-9)
        results = []
        for i in range(len(img)):
            r = {}
            for attr, T in self.text_emb.items():
                logits = 100.0 * (T @ img[i])
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                order = np.argsort(-probs)[:top_k]
                r[attr] = self.vocab[attr][order[0]]
                r[f"{attr}_top"] = [(self.vocab[attr][j], round(float(probs[j]), 3)) for j in order]
            results.append(r)
        return results
