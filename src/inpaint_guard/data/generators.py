"""Real inpainting models behind one call: (rgb, mask, prompt, seed) -> rgb.

torch and diffusers are imported lazily, so the pixel pipeline and its tests run without them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

# (rgb, mask, prompt, seed, *, guidance=None, negative="", strength=None) -> rgb. None = model
# default. strength < 1 starts from the noised original instead of pure noise;
# negative is added to NEGATIVE_PROMPT (e.g. the object being removed). LaMa ignores both.
Generator = Callable[..., np.ndarray]

# Flux Fill is not wired up yet: it is gated and needs quantization to fit in 16 GB.
GEN_RESOLUTION = {"sd2": 512, "sdxl": 1024, "lama": 1024, "kandinsky": 768}
PROMPT_FREE = {"lama"}  # cannot add damage, only hide or remove
# Steer diffusion models toward photographic output. LaMa ignores prompts.
STYLE = "realistic photo"
NEGATIVE_PROMPT = "painting, cartoon, illustration, drawing, text, watermark, smudge, deformed"

_REPOS = {
    "sd2": "sd2-community/stable-diffusion-2-inpainting",  # stabilityai's own repo is gone
    "sdxl": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "kandinsky": "kandinsky-community/kandinsky-2-2-decoder-inpaint",
}
_LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
_LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"


def block_mask(mask: np.ndarray, block: int = 8) -> np.ndarray:
    """Grow the mask to whole 8x8 blocks.

    These models shrink the mask 8x with nearest-neighbour sampling, so a thin scratch would
    partly vanish and never be repainted. Compositing still pastes only the thin mask.
    """
    h, w = mask.shape
    cells = mask.reshape(h // block, block, w // block, block).any(axis=(1, 3))
    return cells.repeat(block, axis=0).repeat(block, axis=1)


def _load_lama(device: str) -> Generator:
    import torch

    path = Path(torch.hub.get_dir()) / "big-lama.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(_LAMA_URL, str(path), hash_prefix=_LAMA_SHA256)
    if hasattr(torch.jit, "load"):
        model = torch.jit.load(str(path), map_location=device).eval()
    else:
        # shortcut: PyTorch 2.16 dropped jit.load and this is the private call it wrapped;
        # port LaMa to a plain nn.Module if that goes too.
        unit = torch._C.CompilationUnit()
        cpp = torch._C.import_ir_module(unit, str(path), torch.device(device), {}, False)
        model = torch.jit._recursive.wrap_cpp_module(cpp).eval()

    def run(rgb, mask, prompt, seed, guidance=None, negative="", strength=None) -> np.ndarray:
        x = torch.from_numpy(rgb.copy()).to(device).permute(2, 0, 1)[None].float() / 255
        m = torch.from_numpy(mask.copy()).to(device)[None, None].float()
        with torch.no_grad():
            y = model(x, m)[0].permute(1, 2, 0).clamp(0, 1)
        return (y * 255).round().byte().cpu().numpy()

    return run


def _load_diffusion(repo: str, device: str, steps: int) -> Generator:
    import torch
    from diffusers import AutoPipelineForInpainting

    half = device.startswith("cuda")
    pipe = AutoPipelineForInpainting.from_pretrained(
        repo,
        torch_dtype=torch.float16 if half else torch.float32,
        # Half-size download. Kandinsky publishes no fp16 files, so it is cast on load.
        variant="fp16" if half and "kandinsky" not in repo else None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    def run(rgb, mask, prompt, seed, guidance=None, negative="", strength=None) -> np.ndarray:
        h, w = mask.shape
        extra = {} if guidance is None else {"guidance_scale": guidance}
        if strength is not None:
            extra["strength"] = strength
        out = pipe(
            # Empty stays empty: "realistic photo" alone invites new objects (a fin on water).
            prompt=f"{prompt}, {STYLE}" if prompt else "",
            negative_prompt=f"{negative}, {NEGATIVE_PROMPT}" if negative else NEGATIVE_PROMPT,
            image=Image.fromarray(rgb),
            mask_image=Image.fromarray(block_mask(mask).astype(np.uint8) * 255),
            height=h,
            width=w,
            num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            **extra,
        ).images[0]
        return np.asarray(out.convert("RGB"), dtype=np.uint8)

    return run


def load_generator(name: str, device: str = "cuda", steps: int = 30) -> Generator:
    if name == "lama":
        return _load_lama(device)
    return _load_diffusion(_REPOS[name], device, steps)
