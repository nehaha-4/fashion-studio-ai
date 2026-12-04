"""Fashion Studio AI web app: design -> predicted demand -> order plan.

Run:
    python -m fashion_studio.studio.app
then open the local URL it prints (usually http://127.0.0.1:7860).
"""

from __future__ import annotations

import gradio as gr
import pandas as pd
from PIL import Image

from .service import Studio

EMPTY = pd.DataFrame()


def _sketch_to_pil(value) -> Image.Image | None:
    """Gradio's sketchpad returns a dict (background / layers / composite); flatten it onto white."""
    if value is None:
        return None
    img = value.get("composite") if isinstance(value, dict) else value
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img, mask=img.split()[-1])
        img = bg
    return img.convert("RGB")


def build_app(studio: Studio) -> gr.Blocks:
    v = studio.vocab
    d = studio.scorer.defaults
    blank = lambda name: gr.Dropdown([""] + v[name], value="", label=f"{name.capitalize()} (blank = auto-detect)")

    def plan(release, stores, price):
        return {"release_date": release or None, "n_stores": int(stores), "price": float(price)}

    with gr.Blocks(title="Fashion Studio AI") as app:
        gr.Markdown("# Fashion Studio AI\n**Design a garment → see how it will sell → know how many to make.**  "
                    "Forecasts come from a model trained on 5,355 real fast-fashion products (VISUELLE 2.0).")
        last = gr.State(None)

        with gr.Accordion("Launch plan", open=False):
            with gr.Row():
                release = gr.Textbox(value=d["release_date"], label="Release date (YYYY-MM-DD)")
                stores = gr.Slider(1, 100, value=d["n_stores"], step=1, label="Number of launch stores")
                price = gr.Number(value=studio.scorer.icfg.get("base_price", 1000), label="Full price per unit")

        with gr.Tab("Text → design"):
            with gr.Row():
                with gr.Column(scale=1):
                    prompt = gr.Textbox(label="Describe the design", lines=3,
                                        placeholder="flowy midi dress with puff sleeves and a square neckline")
                    t_cat, t_col, t_fab = blank("category"), blank("color"), blank("fabric")
                    with gr.Row():
                        n = gr.Slider(1, 4, value=4, step=1, label="Variants")
                        steps = gr.Slider(1, 4, value=4, step=1, label="Steps")
                        seed = gr.Number(value=0, precision=0, label="Seed")
                    t_btn = gr.Button("Generate and forecast", variant="primary")
                with gr.Column(scale=2):
                    t_gal = gr.Gallery(label="Designs", columns=4, height=300)
                    t_tab = gr.Dataframe(label="Forecast and order plan (12 weeks)", wrap=True)
                    t_plot = gr.LinePlot(x="week", y="units", color="design", label="Weekly demand forecast")

        with gr.Tab("Sketch → design"):
            gr.Markdown("Draw a rough silhouette. Uses Stable Diffusion 1.5 + ControlNet, "
                        "so it takes roughly 30–60 s on a 4 GB GPU.")
            with gr.Row():
                with gr.Column(scale=1):
                    sketch = gr.Sketchpad(label="Sketch", type="pil", height=380)
                    s_prompt = gr.Textbox(label="Describe the design", lines=2,
                                          placeholder="red satin slip dress")
                    s_cat, s_col, s_fab = blank("category"), blank("color"), blank("fabric")
                    with gr.Row():
                        s_steps = gr.Slider(10, 30, value=20, step=1, label="Steps")
                        s_seed = gr.Number(value=0, precision=0, label="Seed")
                    s_btn = gr.Button("Generate and forecast", variant="primary")
                with gr.Column(scale=2):
                    s_gal = gr.Gallery(label="Design", columns=2, height=360)
                    s_tab = gr.Dataframe(label="Forecast and order plan", wrap=True)
                    s_plot = gr.LinePlot(x="week", y="units", color="design", label="Weekly demand forecast")

        with gr.Tab("Colourways"):
            gr.Markdown("Recolour one design in many colours and rank the colourways by predicted demand.")
            with gr.Row():
                with gr.Column(scale=1):
                    c_img = gr.Image(label="Design (upload, or use your latest one)", type="pil", height=300)
                    c_last = gr.Button("Use latest generated design")
                    c_colors = gr.CheckboxGroup(v["color"], value=[c for c in ["black", "white", "red", "blue", "beige", "green"] if c in v["color"]],
                                                label="Colours to try")
                    c_cat, c_fab = blank("category"), blank("fabric")
                    c_method = gr.Radio([("Exact: keeps every detail", "exact"),
                                         ("AI: for white or complex garments", "ai")],
                                        value="exact", label="Recolour method")
                    c_btn = gr.Button("Recolour and rank", variant="primary")
                with gr.Column(scale=2):
                    c_gal = gr.Gallery(label="Colourways, best seller first", columns=4, height=300)
                    c_tab = gr.Dataframe(label="Ranking", wrap=True)
                    c_plot = gr.LinePlot(x="week", y="units", color="design", label="Weekly demand forecast")

        # ---------------------------------------------------------------- callbacks
        def run_text(p, cat, col, fab, n_, st, sd, rel, sto, pr):
            paths, table, curves = studio.from_text(p, n=int(n_), steps=int(st), seed=int(sd or 0),
                                                    category=cat, color=col, fabric=fab, **plan(rel, sto, pr))
            return [str(x) for x in paths], table, curves, str(paths[0])

        def run_sketch(sk, p, cat, col, fab, st, sd, rel, sto, pr):
            img = _sketch_to_pil(sk)
            if img is None:
                raise gr.Error("Draw a sketch first.")
            paths, table, curves = studio.from_sketch(img, p, steps=int(st), seed=int(sd or 0),
                                                      category=cat, color=col, fabric=fab, **plan(rel, sto, pr))
            return [str(x) for x in paths], table, curves, str(paths[0])

        def run_colours(img, colors, cat, fab, method, rel, sto, pr):
            if img is None:
                raise gr.Error("Upload a design or click 'Use latest generated design'.")
            if not colors:
                raise gr.Error("Pick at least one colour.")
            paths, table, curves = studio.colourways(img, colors, category=cat, fabric=fab, method=method,
                                                     **plan(rel, sto, pr))
            return [(str(p_), c) for p_, c in zip(paths, table["design"])], table, curves

        t_btn.click(run_text, [prompt, t_cat, t_col, t_fab, n, steps, seed, release, stores, price],
                    [t_gal, t_tab, t_plot, last])
        s_btn.click(run_sketch, [sketch, s_prompt, s_cat, s_col, s_fab, s_steps, s_seed, release, stores, price],
                    [s_gal, s_tab, s_plot, last])
        c_last.click(lambda p: Image.open(p) if p else None, [last], [c_img])
        c_btn.click(run_colours, [c_img, c_colors, c_cat, c_fab, c_method, release, stores, price],
                    [c_gal, c_tab, c_plot])
    return app


def main() -> None:
    print("Loading the design scorer...")
    build_app(Studio()).launch()


if __name__ == "__main__":
    main()
