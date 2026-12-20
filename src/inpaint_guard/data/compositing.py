"""Support-only compositing and the zero-diff leakage assertion.

Rule (CLAUDE.md §4): never use a generator's full output. Its VAE round trip leaves
a global fingerprint on *every* pixel, which the model would learn instead of the
edit. We paste only the blend support back onto the source and prove that every
other pixel is bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inpaint_guard.data.blending import BlendMode, feather_alpha, hard_alpha, poisson_blend
from inpaint_guard.data.imageio import check_mask, check_rgb_uint8


class LeakageError(AssertionError):
    """Pixels outside the edit support differ from the source.

    This is a real exception rather than a bare ``assert`` so that ``python -O``
    cannot strip it.
    """


@dataclass(frozen=True)
class Composite:
    image: np.ndarray  # uint8 HxWx3
    support: np.ndarray  # bool HxW: alpha > 0, the edit region (labels + leakage check)
    alpha: np.ndarray  # float32 HxW
    mode: BlendMode
    feather_radius: int | None


def assert_outside_support_identical(
    source: np.ndarray, result: np.ndarray, support: np.ndarray
) -> None:
    outside = ~support
    diff = source[outside] != result[outside]
    if diff.any():
        n = int(diff.any(axis=-1).sum())
        raise LeakageError(f"{n} pixel(s) outside the edit support differ from the source")


def composite(
    source: np.ndarray,
    generated: np.ndarray,
    mask: np.ndarray,
    mode: BlendMode,
    feather_radius: int | None = None,
) -> Composite:
    """Blend ``generated`` into ``source`` over ``mask``. Pixels outside the support are untouched.

    ``generated`` may differ from ``source`` everywhere (e.g. a full VAE decode); only
    its values inside the support are ever read.
    """
    check_rgb_uint8(source, "source")
    check_rgb_uint8(generated, "generated")
    if generated.shape != source.shape:
        raise ValueError(f"generated shape {generated.shape} != source {source.shape}")
    mask = check_mask(mask, source.shape[:2])

    out = source.copy()  # invariant by construction: we only ever write out[support]
    if mode == "poisson":
        alpha = hard_alpha(mask)
        support = alpha > 0
        out[support] = poisson_blend(source, generated, mask)[support]
    elif mode in ("hard", "feather"):
        if mode == "feather":
            if feather_radius is None:
                raise ValueError("feather mode needs feather_radius")
            alpha = feather_alpha(mask, feather_radius)
        else:
            alpha = hard_alpha(mask)
        support = alpha > 0
        a = alpha[support][:, None]
        mixed = a * generated[support].astype(np.float32) + (1.0 - a) * source[support]
        out[support] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"unknown blend mode {mode!r}")

    # Defence in depth: re-verify the invariant independently of how it was achieved.
    assert_outside_support_identical(source, out, support)
    return Composite(out, support, alpha, mode, feather_radius if mode == "feather" else None)
