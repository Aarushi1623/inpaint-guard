"""Randomized generation scale: context crop -> resize to generator res -> inpaint -> resize back.

Diffusion inpainters run at a fixed native resolution (SD2: 512, SDXL: 1024). Real
tools crop around the edit, resize, generate and resize back, which leaves
resampling traces on every positive. DESIGN.md §5 handles this in two ways:

1. The context size is randomized, so the generated region's scale factor varies.
2. The *same* function runs with ``identity_inpaint`` to produce negatives whose
   real content went through identical resampling (counterfactual decoys).

This module is generator-agnostic. Diffusers wrappers come in Phase 1b and only
need to satisfy :data:`InpaintFn`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from inpaint_guard.data.blending import MAX_FEATHER_RADIUS
from inpaint_guard.data.degradations import RESAMPLE_FILTERS, _pick

# (rgb uint8 HxWx3, mask bool HxW) -> rgb uint8 HxWx3, same size. H and W are multiples
# of 64 with H*W ~ gen_resolution^2 (exactly r x r for a square crop).
InpaintFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def identity_inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Resampling decoy: real pixels pass through the generation-scale path unchanged."""
    return rgb.copy()


@dataclass(frozen=True)
class GenScaleConfig:
    gen_resolution: int  # 512 for SD2, 1024 for SDXL
    context_range: tuple[float, float] = (1.5, 4.0)  # crop side / mask bbox side
    min_crop: int = 256


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("empty mask")
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def _axis_start(lo: int, hi: int, length: int, dim: int, rng: np.random.Generator) -> int:
    """Random start so [start, start+length) holds [lo, hi), clipped to [0, dim)."""
    first, last = max(0, hi - length), min(dim - length, max(0, lo))
    return int(rng.integers(first, last + 1)) if last >= first else max(0, min(dim - length, lo))


def context_box(
    mask: np.ndarray, cfg: GenScaleConfig, rng: np.random.Generator
) -> tuple[int, int, int, int]:
    """Crop (y0, x0, height, width) around the mask, with random context and jitter.

    The crop holds the mask bbox plus ``MAX_FEATHER_RADIUS`` on each side (clipped to the
    image), so the feather band blends with generated pixels, not source-through-source.
    It is square when that fits. A mask longer than the image's short side (a long
    scratch) gets a rectangle that spans the short side and is just long enough.
    """
    h, w = mask.shape
    y0, x0, y1, x1 = _mask_bbox(mask)
    m = MAX_FEATHER_RADIUS
    need = max(y1 - y0, x1 - x0) + 2 * m
    side = int(max(y1 - y0, x1 - x0) * rng.uniform(*cfg.context_range))
    side = max(side, need, cfg.min_crop)
    side = min(side, max(need, min(h, w)))  # short side, unless the mask itself needs more
    ch, cw = min(side, h), min(side, w)
    return _axis_start(y0 - m, y1 + m, ch, h, rng), _axis_start(x0 - m, x1 + m, cw, w, rng), ch, cw


def _gen_size(ch: int, cw: int, r: int) -> tuple[int, int]:
    """~r*r pixels at the crop's aspect ratio, each side a multiple of 64 (r x r if square)."""
    if ch == cw:
        return r, r
    a = (ch / cw) ** 0.5
    return max(64, round(r * a / 64) * 64), max(64, round(r / a / 64) * 64)


def generate_full(
    source: np.ndarray,
    mask: np.ndarray,
    inpaint_fn: InpaintFn,
    cfg: GenScaleConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Return a full-size 'generated' image (only the crop differs) plus metadata.

    The caller must still run :func:`compositing.composite` with the *original*
    full-resolution mask. This function never decides which pixels count as edited.
    """
    y0, x0, ch, cw = context_box(mask, cfg, rng)
    gh, gw = _gen_size(ch, cw, cfg.gen_resolution)
    down = _pick(rng, list(RESAMPLE_FILTERS))
    up = _pick(rng, list(RESAMPLE_FILTERS))

    crop = Image.fromarray(source[y0 : y0 + ch, x0 : x0 + cw])
    mcrop = Image.fromarray(mask[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32))
    crop_g = np.asarray(crop.resize((gw, gh), RESAMPLE_FILTERS[down]))
    # Any coverage counts, so thin masks never shrink or vanish at generator resolution.
    mask_g = np.asarray(mcrop.resize((gw, gh), Image.BOX)) > 0

    out_g = inpaint_fn(crop_g, mask_g)
    if out_g.shape != (gh, gw, 3) or out_g.dtype != np.uint8:
        raise TypeError(
            f"inpaint_fn must return uint8 {(gh, gw, 3)}, got {out_g.dtype} {out_g.shape}"
        )
    back = np.asarray(Image.fromarray(out_g).resize((cw, ch), RESAMPLE_FILTERS[up]))

    full = source.copy()
    full[y0 : y0 + ch, x0 : x0 + cw] = back
    meta = {
        "crop": [y0, x0, ch, cw],
        "gen_size": [gh, gw],
        "scale": gh / ch,
        "filter_down": down,
        "filter_up": up,
    }
    return full, meta
