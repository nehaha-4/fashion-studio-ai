"""AI design generation, sized for a 4 GB GPU (e.g. RTX 2050).

- Text -> design: SD-Turbo (512x512, 1-4 steps, a few seconds per image).
- Sketch -> design: Stable Diffusion 1.5 + ControlNet (scribble), with CPU offload to fit 4 GB.

Models download from Hugging Face on first use (~2.5 GB for SD-Turbo, ~3 GB for the sketch models).
Licences: SD-Turbo is released by Stability AI for non-commercial use; SD 1.5 and the ControlNet
under CreativeML OpenRAIL-M. Fine for a portfolio project; check before any commercial use.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

TEXT_MODEL = "stabilityai/sd-turbo"
SKETCH_BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SKETCH_CONTROLNET = "lllyasviel/sd-controlnet-scribble"

# VISUELLE 2.0 product images are catalogue shots of the garment alone on a plain background, so we
# generate the same style: it keeps new designs close to what the forecaster was trained on.
# SD-Turbo ignores negative prompts (it runs without classifier-free guidance) and pays most
# attention to the start of the prompt, so the "garment only" instruction goes FIRST.
LEAD = "flat lay product photo of a single"
STYLE = ("garment only, no person, no model, laid flat, front view, entire garment visible, "
         "centered with empty space around it, "
         "on a pure white background, e-commerce catalogue, soft even studio lighting, high detail")
NEGATIVE = "person, model, woman, face, hands, mannequin, text, logo, watermark, busy background, multiple garments"


def build_prompt(description: str, category: str | None = None, color: str | None = None,
                 fabric: str | None = None) -> str:
    core = " ".join(p for p in [color, fabric, category] if p)
    desc = description.strip()
    subject = f"{core} {desc}".strip() if core else (desc or "women's fashion garment")
    return f"{LEAD} {subject}, {STYLE}"


def _device_and_dtype():
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


class TextToDesign:
    """SD-Turbo text-to-image. Loads lazily on first call."""

    def __init__(self, model_id: str = TEXT_MODEL):
        self.model_id = model_id
        self.pipe = None

    def _load(self):
        import torch
        from diffusers import AutoPipelineForText2Image

        device, dtype = _device_and_dtype()
        kwargs = {"torch_dtype": dtype}
        if dtype == torch.float16:
            kwargs["variant"] = "fp16"
        self.pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **kwargs).to(device)
        self.pipe.enable_attention_slicing()
        self.pipe.set_progress_bar_config(disable=True)

    def recolor(self, image: Image.Image, prompt: str, strength: float = 0.5, steps: int = 4,
                seed: int = 0) -> Image.Image:
        """AI recolour: redraw the same design from the prompt, keeping layout and silhouette.

        Reuses the already-loaded SD-Turbo weights (no extra download). Useful for white or
        complex garments where the exact pixel recolour cannot separate garment and background.
        """
        import torch
        from diffusers import AutoPipelineForImage2Image

        if self.pipe is None:
            self._load()
        if getattr(self, "img2img", None) is None:
            self.img2img = AutoPipelineForImage2Image.from_pipe(self.pipe)
            self.img2img.set_progress_bar_config(disable=True)
        steps = max(steps, int(np.ceil(1 / strength)))   # SD-Turbo needs steps * strength >= 1
        g = torch.Generator(device="cpu").manual_seed(seed)
        return self.img2img(prompt=prompt, image=image.convert("RGB").resize((512, 512)), strength=strength,
                            num_inference_steps=steps, guidance_scale=0.0, generator=g).images[0]

    def __call__(self, prompt: str, n: int = 4, steps: int = 4, seed: int = 0, size: int = 512) -> list[Image.Image]:
        import torch

        if self.pipe is None:
            self._load()
        images = []
        for i in range(n):  # one at a time keeps peak VRAM low on 4 GB cards
            g = torch.Generator(device="cpu").manual_seed(seed + i)
            images += self.pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                                height=size, width=size, generator=g).images
        return images


def prepare_sketch(sketch: Image.Image, size: int = 512) -> Image.Image:
    """ControlNet-scribble expects WHITE lines on BLACK. Accepts either style and fixes it."""
    gray = ImageOps.exif_transpose(sketch).convert("L").resize((size, size))
    arr = np.asarray(gray, dtype=np.float32)
    if arr.mean() > 127:            # dark lines on a light background -> invert
        arr = 255 - arr
    arr = np.where(arr > 64, 255, 0).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


class SketchToDesign:
    """SD 1.5 + ControlNet scribble, with model CPU offload so it fits in 4 GB of VRAM."""

    def __init__(self, base: str = SKETCH_BASE, controlnet: str = SKETCH_CONTROLNET):
        self.base, self.controlnet_id = base, controlnet
        self.pipe = None

    def _load(self):
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

        device, dtype = _device_and_dtype()
        controlnet = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=dtype)
        kwargs = {"controlnet": controlnet, "torch_dtype": dtype, "safety_checker": None,
                  "requires_safety_checker": False}
        try:
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.base, variant="fp16" if dtype == torch.float16 else None, **kwargs)
        except (OSError, ValueError):   # repo without an fp16 variant
            pipe = StableDiffusionControlNetPipeline.from_pretrained(self.base, **kwargs)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        if device == "cuda":
            pipe.enable_model_cpu_offload()   # moves each sub-model to the GPU only while it runs
        pipe.enable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def __call__(self, sketch: Image.Image, prompt: str, n: int = 1, steps: int = 20, seed: int = 0,
                 strength: float = 1.0) -> list[Image.Image]:
        import torch

        if self.pipe is None:
            self._load()
        control = prepare_sketch(sketch)
        images = []
        for i in range(n):
            g = torch.Generator(device="cpu").manual_seed(seed + i)
            images += self.pipe(prompt=prompt, negative_prompt=NEGATIVE, image=control,
                                num_inference_steps=steps, guidance_scale=7.0,
                                controlnet_conditioning_scale=strength, generator=g).images
        return images
