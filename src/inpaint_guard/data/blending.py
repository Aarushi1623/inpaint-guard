"""Blend operators: hard paste, truncated-Gaussian feather, Poisson.

All three are randomized during data generation (DESIGN.md §5), so the model can't
key on a single seam signature. Each operator defines an alpha matte, and its
*support* (alpha > 0) is the edit region used for labels and the leakage assertion.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import splu

from inpaint_guard.data.degradations import _pick

BlendMode = Literal["hard", "feather", "poisson"]
BLEND_MODES: tuple[BlendMode, ...] = ("hard", "feather", "poisson")
FEATHER_RADIUS_RANGE = (2, 15)  # px, inclusive (DESIGN.md §5)
MAX_FEATHER_RADIUS = FEATHER_RADIUS_RANGE[1]
FEATHER_MIN_ALPHA = 0.05  # below this, outside the mask, a blended pixel rounds back to source


def hard_alpha(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.float32)


def feather_alpha(mask: np.ndarray, radius: int) -> np.ndarray:
    """Gaussian-feathered alpha with *finite* support.

    A plain Gaussian has infinite support (every pixel would get alpha > 0). We
    truncate the kernel at ``radius`` with sigma = radius / 3, so alpha is zero beyond
    the mask dilated by a (2r+1)x(2r+1) square. Outside the mask, alpha below
    ``FEATHER_MIN_ALPHA`` is also set to 0: such pixels round back to the source value,
    so labelling them edited would be wrong (owner decision, 2026-12-19). Mask pixels
    keep their alpha, however small, so an isolated mask pixel never leaves the support.
    The feather runs both inward (alpha < 1 just inside the mask edge) and outward.
    """
    if radius < 1:
        raise ValueError("feather radius must be >= 1")
    alpha = gaussian_filter(
        mask.astype(np.float64), sigma=radius / 3.0, radius=radius, mode="constant", cval=0.0
    )
    alpha[(alpha < FEATHER_MIN_ALPHA) & ~mask.astype(bool)] = 0.0
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def poisson_blend(source: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Seamless cloning: import generated gradients inside ``mask`` with source boundary values.

    This solves the discrete Poisson equation over the mask pixels only, with Dirichlet
    boundary values taken from ``source`` and Neumann conditions at the image border.
    Because unknowns exist only for mask pixels, nothing outside the mask can change.
    That's why we don't use cv2.seamlessClone: it has ±1 px placement quirks, rejects
    masks touching the border, and operates on a bounding-box ROI.

    Cost: one sparse LU factorisation shared by the three channels: ~1 s for a
    ~250k-pixel mask on CPU, growing faster than linearly with mask size.
    """
    mask = mask.astype(bool)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    n = ys.size
    out = source.copy()
    if n == 0:
        return out
    if n == h * w:
        raise ValueError("Poisson blend needs at least one boundary pixel outside the mask")

    index = np.full((h, w), -1, dtype=np.int64)
    index[ys, xs] = np.arange(n)
    src = source.astype(np.float64)
    gen = generated.astype(np.float64)

    diag = np.zeros(n)
    rhs = np.zeros((n, 3))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        p = np.nonzero(inb)[0]
        qy, qx = ny[inb], nx[inb]
        diag[p] += 1.0
        rhs[p] += gen[ys[p], xs[p]] - gen[qy, qx]  # guidance field: generated gradients
        q_in = mask[qy, qx]
        rows.append(p[q_in])
        cols.append(index[qy[q_in], qx[q_in]])
        rhs[p[~q_in]] += src[qy[~q_in], qx[~q_in]]  # Dirichlet boundary from source

    r = np.concatenate(rows)
    c = np.concatenate(cols)
    off = sparse.coo_matrix((-np.ones(r.size), (r, c)), shape=(n, n))
    a = (off + sparse.diags(diag)).tocsc()
    # MMD on A+A^T suits this symmetric matrix: ~2.5x faster than the COLAMD default.
    # shortcut: still ~7 s per 1M mask px, ~33 s per 2.25M; cap mask size if generation is too slow.
    sol = splu(a, permc_spec="MMD_AT_PLUS_A").solve(rhs)
    out[ys, xs] = np.clip(np.rint(sol), 0, 255).astype(np.uint8)
    return out


def sample_blend(rng: np.random.Generator) -> tuple[BlendMode, int | None]:
    """Uniformly pick a blend mode (and a feather radius when relevant)."""
    mode: BlendMode = _pick(rng, BLEND_MODES)
    radius = int(rng.integers(FEATHER_RADIUS_RANGE[0], FEATHER_RADIUS_RANGE[1] + 1))
    return mode, (radius if mode == "feather" else None)
