"""Generate designs from text and score them, from the command line.

Usage:
    python -m fashion_studio.studio.cli "flowy midi dress with puff sleeves" --n 4
    python -m fashion_studio.studio.cli "oversized knit cardigan" --category "long cardigan" --release 2020-09-07 --stores 30
    python -m fashion_studio.studio.cli --colourways results/studio/my_design.png --colors black white red "light blue"

Images are saved in results/studio/, along with a CSV of the forecasts.
"""

from __future__ import annotations

import argparse
import time

from PIL import Image

from .service import Studio


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", default="", help="design description")
    ap.add_argument("--n", type=int, default=4, help="number of variants")
    ap.add_argument("--steps", type=int, default=4, help="SD-Turbo steps (1-4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--category", default=None)
    ap.add_argument("--color", default=None)
    ap.add_argument("--fabric", default=None)
    ap.add_argument("--release", default=None, help="planned release date, e.g. 2020-03-02")
    ap.add_argument("--stores", type=int, default=None, help="number of launch stores")
    ap.add_argument("--colourways", default=None, help="image to recolour instead of generating")
    ap.add_argument("--colors", nargs="*", default=["black", "white", "red", "blue", "beige", "green"])
    ap.add_argument("--method", choices=["exact", "ai"], default="exact",
                    help="colourway recolour method: exact pixels, or AI redraw (for white garments)")
    args = ap.parse_args()

    studio = Studio()
    plan = {"release_date": args.release, "n_stores": args.stores}
    t0 = time.time()
    if args.colourways:
        paths, table, _ = studio.colourways(Image.open(args.colourways), args.colors, category=args.category,
                                            fabric=args.fabric, method=args.method, description=args.prompt, **plan)
    else:
        if not args.prompt:
            ap.error("give a design description, or --colourways IMAGE")
        paths, table, _ = studio.from_text(args.prompt, n=args.n, steps=args.steps, seed=args.seed,
                                           category=args.category, color=args.color, fabric=args.fabric, **plan)
    csv = studio.out_dir / f"{paths[0].stem.rsplit('_', 1)[0]}_forecast.csv"
    table.to_csv(csv, index=False)
    print(table.to_markdown(index=False))
    print(f"\n{len(paths)} images + forecast saved to {studio.out_dir}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
