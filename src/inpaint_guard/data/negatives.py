"""Real-on-real splice decoys (labelled negative).

These go through the *same* :func:`composite` call and blend modes as positives. The
seam statistics are then identical across classes, and only generated content
separates them. The donor must come from the same split (enforced in splits.py).
"""

from __future__ import annotations

import numpy as np

from inpaint_guard.data.blending import MAX_FEATHER_RADIUS, BlendMode
from inpaint_guard.data.compositing import Composite, composite


def splice_real(
    source: np.ndarray,
    donor: np.ndarray,
    mask: np.ndarray,
    mode: BlendMode,
    feather_radius: int | None,
    rng: np.random.Generator,
) -> Composite:
    """Paste a random real region of ``donor`` into ``source`` over ``mask``."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("empty mask")
    m = MAX_FEATHER_RADIUS  # cover the feather band with donor pixels too
    y0, x0 = max(0, int(ys.min()) - m), max(0, int(xs.min()) - m)
    y1, x1 = min(h, int(ys.max()) + 1 + m), min(w, int(xs.max()) + 1 + m)
    bh, bw = y1 - y0, x1 - x0
    dh, dw = donor.shape[:2]
    if dh < bh or dw < bw:
        raise ValueError("donor smaller than the mask region")
    dy = int(rng.integers(0, dh - bh + 1))
    dx = int(rng.integers(0, dw - bw + 1))

    generated = source.copy()
    generated[y0:y1, x0:x1] = donor[dy : dy + bh, dx : dx + bw]
    return composite(source, generated, mask, mode, feather_radius)
