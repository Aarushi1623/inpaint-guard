"""Image decoding to a canonical uint8 RGB array.

Every pipeline stage works on ``uint8`` HxWx3 arrays. Bit-exact leakage checks are
only meaningful on integer pixels, so float conversion happens locally inside ops
and never at stage boundaries.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()  # required dep: HEIC decode + phone-like pre-encode


def load_rgb(src: str | Path | bytes) -> np.ndarray:
    """Decode JPEG/PNG/HEIC to uint8 RGB, applying EXIF orientation first.

    EXIF transpose must happen before anything else. Otherwise heatmap coordinates
    refer to the sensor orientation rather than what the adjuster sees.
    """
    fp = io.BytesIO(src) if isinstance(src, bytes) else src
    with Image.open(fp) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I"):  # 16-bit PNG: convert("RGB") would clip, not scale
            g = (np.asarray(im).astype(np.int64) >> 8).clip(0, 255).astype(np.uint8)
            return np.repeat(g[..., None], 3, axis=-1)
        rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8).copy()


def check_rgb_uint8(img: np.ndarray, name: str = "image") -> None:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise TypeError(f"{name} must be uint8 HxWx3, got {img.dtype} {img.shape}")


def check_mask(mask: np.ndarray, shape: tuple[int, int], name: str = "mask") -> np.ndarray:
    if mask.shape != shape:
        raise ValueError(f"{name} shape {mask.shape} != image shape {shape}")
    return mask.astype(bool, copy=False)
