from __future__ import annotations

import numpy as np
import pytest


def textured_image(rng: np.random.Generator, h: int = 192, w: int = 256) -> np.ndarray:
    """Smooth gradient + noise, so blends and JPEG have real structure to act on."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx / w * 200, yy / h * 200, (xx + yy) / (h + w) * 200], axis=-1)
    noise = rng.normal(0, 12, size=(h, w, 3))
    return np.clip(base + noise + 20, 0, 255).astype(np.uint8)


def blob_mask(
    rng: np.random.Generator, h: int, w: int, touch_border: bool = False
) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    if touch_border:
        cy, cx = 0, int(rng.integers(w // 4, 3 * w // 4))
    else:
        cy, cx = int(rng.integers(h // 3, 2 * h // 3)), int(rng.integers(w // 3, 2 * w // 3))
    ry, rx = int(rng.integers(8, h // 5)), int(rng.integers(8, w // 5))
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def fake_generator(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Stand-in for a diffusion inpainter. Like a VAE, it changes EVERY pixel."""
    out = rgb.astype(np.int16)
    out = out + 7  # global "VAE fingerprint" outside the mask
    out[mask] = 255 - out[mask]  # obviously different content inside
    return np.clip(out, 0, 255).astype(np.uint8)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
