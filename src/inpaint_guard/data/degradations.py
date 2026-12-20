"""Phone-like pre-encode and the robustness-contract degradations.

Global ops transform ``(image, edit_map)`` jointly. ``edit_map`` is float32 in [0, 1]
and is resampled with area averaging (BOX), so labels stay fractional after a
resize. JPEG and sharpening don't move pixels, so they leave the edit map unchanged.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from inpaint_guard.data.imageio import load_rgb  # this import also registers the HEIF plugin

RESAMPLE_FILTERS: dict[str, int] = {
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "lanczos": Image.LANCZOS,
    "box": Image.BOX,  # area averaging
}
_SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


# ---------------------------------------------------------------- primitive ops
def encode_jpeg(img: np.ndarray, quality: int, subsampling: str = "4:2:0") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(
        buf, format="JPEG", quality=int(quality), subsampling=_SUBSAMPLING[subsampling]
    )
    return buf.getvalue()


def encode_heic(img: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="HEIF", quality=int(quality))
    return buf.getvalue()


def jpeg(img: np.ndarray, quality: int, subsampling: str = "4:2:0") -> np.ndarray:
    return load_rgb(encode_jpeg(img, quality, subsampling))


def unsharp(img: np.ndarray, radius: float, percent: int, threshold: int) -> np.ndarray:
    f = ImageFilter.UnsharpMask(radius=radius, percent=int(percent), threshold=int(threshold))
    return np.asarray(Image.fromarray(img).filter(f), dtype=np.uint8).copy()


def resize_pair(
    img: np.ndarray, edit_map: np.ndarray, size_wh: tuple[int, int], filter_name: str
) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(Image.fromarray(img).resize(size_wh, RESAMPLE_FILTERS[filter_name]))
    em = Image.fromarray(edit_map.astype(np.float32)).resize(size_wh, Image.BOX)  # mode "F"
    return out.astype(np.uint8), np.clip(np.asarray(em, dtype=np.float32), 0.0, 1.0)


def _pick(rng: np.random.Generator, options: list | tuple):
    return options[int(rng.integers(len(options)))]


# ---------------------------------------------------------------- source pre-encode
@dataclass(frozen=True)
class PhoneEncodeConfig:
    p_heic: float = 0.2
    jpeg_quality: tuple[int, int] = (90, 97)
    heic_quality: tuple[int, int] = (80, 95)
    sharpen_radius: tuple[float, float] = (1.0, 2.0)
    sharpen_percent: tuple[int, int] = (40, 90)


def phone_preencode(
    img: np.ndarray, rng: np.random.Generator, cfg: PhoneEncodeConfig = PhoneEncodeConfig()
) -> tuple[bytes, dict]:
    """Make a clean RAISE photo look like phone output *before* inpainting (DESIGN.md §5 step 1).

    Returns the encoded file. Run once per source photo and keep that file: every sample
    from that source then shares one "camera file", like real claims photos do.
    """
    r = float(rng.uniform(*cfg.sharpen_radius))
    pct = int(rng.integers(cfg.sharpen_percent[0], cfg.sharpen_percent[1] + 1))
    out = unsharp(img, r, pct, threshold=2)
    if rng.random() < cfg.p_heic:
        q = int(rng.integers(cfg.heic_quality[0], cfg.heic_quality[1] + 1))
        return encode_heic(out, q), {"sharpen": [r, pct], "codec": "heic", "quality": q}
    q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
    return encode_jpeg(out, q, "4:2:0"), {"sharpen": [r, pct], "codec": "jpeg", "quality": q}


# ---------------------------------------------------------------- contract augmentations
@dataclass(frozen=True)
class ContractConfig:
    p_social: float = 0.25
    p_resize: float = 0.6
    resize_range: tuple[float, float] = (0.5, 1.0)
    p_jpeg: float = 0.9
    jpeg_range: tuple[int, int] = (60, 95)
    social_long_edges: tuple[int, ...] = (1080, 1600)
    social_quality: tuple[int, int] = (70, 85)


def social_media_sim(
    img: np.ndarray, edit_map: np.ndarray, rng: np.random.Generator, cfg: ContractConfig
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Messaging-app round trip: downscale long edge (never upscale), light USM, JPEG 4:2:0."""
    target = int(_pick(rng, cfg.social_long_edges))
    h, w = img.shape[:2]
    filt = _pick(rng, list(RESAMPLE_FILTERS))
    op: dict = {"op": "social", "long_edge": target, "filter": filt}
    if max(h, w) > target:
        s = target / max(h, w)
        img, edit_map = resize_pair(img, edit_map, (round(w * s), round(h * s)), filt)
    r, pct = float(rng.uniform(0.8, 1.2)), int(rng.integers(20, 51))
    img = unsharp(img, r, pct, threshold=3)
    q = int(rng.integers(cfg.social_quality[0], cfg.social_quality[1] + 1))
    img = jpeg(img, q, "4:2:0")
    op.update({"usm": [r, pct], "quality": q})
    return img, edit_map, op


def contract_augment(
    img: np.ndarray,
    edit_map: np.ndarray,
    rng: np.random.Generator,
    cfg: ContractConfig = ContractConfig(),
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Apply a random draw from the robustness contract to the *whole* image.

    The applied ops are returned so that degradation curves can be broken down later.
    """
    ops: list[dict] = []
    if rng.random() < cfg.p_social:
        img, edit_map, op = social_media_sim(img, edit_map, rng, cfg)
        return img, edit_map, [op]
    if rng.random() < cfg.p_resize:
        s = float(rng.uniform(*cfg.resize_range))
        h, w = img.shape[:2]
        filt = _pick(rng, list(RESAMPLE_FILTERS))
        size = (max(1, round(w * s)), max(1, round(h * s)))
        img, edit_map = resize_pair(img, edit_map, size, filt)
        ops.append({"op": "resize", "scale": s, "filter": filt})
    if rng.random() < cfg.p_jpeg:
        q = int(rng.integers(cfg.jpeg_range[0], cfg.jpeg_range[1] + 1))
        img = jpeg(img, q, _pick(rng, ["4:2:0", "4:4:4"]))
        ops.append({"op": "jpeg", "quality": q})
    return img, edit_map, ops
